// Windows only, and only the CUDA pure-rigid direct solve calls this module.
// The operating system remains in charge of scheduling within the selected
// CPU sets. Explicit process/thread sets and affinity limits take precedence.

#[derive(Clone, Copy, Debug)]
struct Cpu {
    id: u32,
    group: u16,
    logical: u8,
    efficiency: u8,
    flags: u8,
}

// CPU_SET_INFORMATION flags: parked, allocated, allocated-to-this-process.
fn select(cpus: &[Cpu], group: u16, allowed: usize) -> Vec<u32> {
    // Parking is transient. Infer hybrid topology from all allowed, available
    // sets first, then select only currently unparked sets in the top class.
    let allowed_cpus = cpus.iter().filter(|cpu| {
        cpu.group == group
            && (cpu.logical as usize) < usize::BITS as usize
            && allowed & (1usize << cpu.logical) != 0
            && (cpu.flags & 2 == 0 || cpu.flags & 4 != 0)
    });
    let Some(min) = allowed_cpus.clone().map(|cpu| cpu.efficiency).min() else { return vec![] };
    let Some(max) = allowed_cpus.clone().map(|cpu| cpu.efficiency).max() else { return vec![] };
    if min == max { return vec![]; }
    let mut ids: Vec<u32> = allowed_cpus.filter(|cpu| cpu.efficiency == max && cpu.flags & 1 == 0).map(|cpu| cpu.id).collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn selection_rejection(chosen: &[u32]) -> Option<&'static str> {
    if chosen.is_empty() { Some("empty_selection_or_homogeneous") }
    else if chosen.len() < 2 { Some("insufficient_high_performance_sets") }
    else { None }
}

#[cfg(all(target_os = "windows", feature = "cuda", not(feature = "cpu")))]
mod windows {
    use super::{select, selection_rejection, Cpu};
    use std::ffi::c_void;
    use std::ptr;

    type Handle = *mut c_void;
    type Bool = i32;
    type GetSystemSets = unsafe extern "system" fn(*mut c_void, u32, *mut u32, Handle, u32) -> Bool;
    type GetThreadSets = unsafe extern "system" fn(Handle, *mut u32, u32, *mut u32) -> Bool;
    type GetProcessSets = unsafe extern "system" fn(Handle, *mut u32, u32, *mut u32) -> Bool;
    type SetThreadSets = unsafe extern "system" fn(Handle, *const u32, u32) -> Bool;

    #[repr(C)]
    struct GroupAffinity { mask: usize, group: u16, reserved: [u16; 3] }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> Handle;
        fn GetProcAddress(module: Handle, name: *const std::ffi::c_char) -> *mut c_void;
        fn GetCurrentProcess() -> Handle;
        fn GetCurrentThread() -> Handle;
        fn GetProcessAffinityMask(process: Handle, process_mask: *mut usize, system_mask: *mut usize) -> Bool;
        fn GetThreadGroupAffinity(thread: Handle, affinity: *mut GroupAffinity) -> Bool;
        fn GetActiveProcessorGroupCount() -> u16;
    }

    struct Guard { get: GetThreadSets, set: SetThreadSets, chosen: Vec<u32> }

    impl Drop for Guard {
        fn drop(&mut self) {
            unsafe {
                // Do not undo an explicit selection made after ours.
                let mut now = vec![0u32; self.chosen.len()];
                let mut count = 0;
                if (self.get)(GetCurrentThread(), now.as_mut_ptr(), now.len() as u32, &mut count) != 0
                    && count as usize == now.len()
                {
                    now.sort_unstable();
                    if now == self.chosen {
                        (self.set)(GetCurrentThread(), ptr::null(), 0);
                    }
                }
            }
        }
    }

    unsafe fn begin() -> Option<Guard> {
        let trace = std::env::var_os("PPF_BODY_PERFORMANCE_CORE_TRACE").is_some_and(|v| v == "1");
        macro_rules! skip {
            ($reason:expr) => {{
                if trace { eprintln!("PPF_BODY_PERFORMANCE_CORE active=false reason={}", $reason); }
                return None;
            }};
        }
        if std::env::var_os("PPF_BODY_PERFORMANCE_CORE").is_some_and(|v| v == "0") { skip!("disabled"); }
        if GetActiveProcessorGroupCount() != 1 { skip!("unsupported_processor_groups"); }
        let library: Vec<u16> = "kernel32.dll\0".encode_utf16().collect();
        let module = GetModuleHandleW(library.as_ptr());
        if module.is_null() { skip!("api_kernel32"); }
        let system = GetProcAddress(module, b"GetSystemCpuSetInformation\0".as_ptr().cast());
        let get_thread = GetProcAddress(module, b"GetThreadSelectedCpuSets\0".as_ptr().cast());
        let get_process = GetProcAddress(module, b"GetProcessDefaultCpuSets\0".as_ptr().cast());
        let set_thread = GetProcAddress(module, b"SetThreadSelectedCpuSets\0".as_ptr().cast());
        if [system, get_thread, get_process, set_thread].iter().any(|p| p.is_null()) { skip!("api_cpu_sets_unavailable"); }
        let system: GetSystemSets = std::mem::transmute(system);
        let get_thread: GetThreadSets = std::mem::transmute(get_thread);
        let get_process: GetProcessSets = std::mem::transmute(get_process);
        let set_thread: SetThreadSets = std::mem::transmute(set_thread);
        let process = GetCurrentProcess();
        let thread = GetCurrentThread();
        let mut count = 0u32;
        // Explicit CPU-set choices belong to the caller, even when compatible.
        let thread_ok = get_thread(thread, ptr::null_mut(), 0, &mut count);
        if count != 0 { skip!("existing_thread_cpu_sets"); }
        if thread_ok == 0 { skip!("api_get_thread_cpu_sets"); }
        let process_ok = get_process(process, ptr::null_mut(), 0, &mut count);
        if count != 0 { skip!("existing_process_cpu_sets"); }
        if process_ok == 0 { skip!("api_get_process_cpu_sets"); }
        let (mut process_mask, mut system_mask) = (0usize, 0usize);
        let mut affinity = GroupAffinity { mask: 0, group: 0, reserved: [0; 3] };
        if GetProcessAffinityMask(process, &mut process_mask, &mut system_mask) == 0
            || GetThreadGroupAffinity(thread, &mut affinity) == 0 { skip!("api_get_affinity"); }
        let allowed = process_mask & system_mask & affinity.mask;
        if allowed == 0 { skip!("empty_affinity"); }
        let mut needed = 0u32;
        system(ptr::null_mut(), 0, &mut needed, process, 0);
        if needed == 0 || needed > 16 * 1024 * 1024 { skip!("api_cpu_sets_size"); }
        // u64 storage supplies SYSTEM_CPU_SET_INFORMATION's required alignment.
        let mut storage = vec![0u64; (needed as usize + 7) / 8];
        let mut returned = needed;
        if system(storage.as_mut_ptr().cast(), needed, &mut returned, process, 0) == 0 || returned > needed {
            skip!("api_cpu_sets_query");
        }
        let bytes = std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), returned as usize);
        let mut cpus = Vec::new();
        let mut at = 0usize;
        while at < bytes.len() {
            if bytes.len() - at < 8 { skip!("invalid_cpu_sets_buffer"); }
            let size = u32::from_ne_bytes(bytes[at..at+4].try_into().unwrap()) as usize;
            let kind = u32::from_ne_bytes(bytes[at+4..at+8].try_into().unwrap());
            if size < 8 || size > bytes.len() - at { skip!("invalid_cpu_sets_buffer"); }
            if kind == 0 {
                if size < 32 { skip!("invalid_cpu_sets_buffer"); }
                cpus.push(Cpu {
                    id: u32::from_ne_bytes(bytes[at+8..at+12].try_into().unwrap()),
                    group: u16::from_ne_bytes(bytes[at+12..at+14].try_into().unwrap()),
                    logical: bytes[at+14], efficiency: bytes[at+18], flags: bytes[at+19],
                });
            }
            at += size;
        }
        let chosen = select(&cpus, affinity.group, allowed);
        if let Some(reason) = selection_rejection(&chosen) { skip!(reason); }
        if set_thread(thread, chosen.as_ptr(), chosen.len() as u32) == 0 { skip!("api_set_thread_cpu_sets"); }
        if trace {
            eprintln!("PPF_BODY_PERFORMANCE_CORE active=true sets={}", chosen.len());
        }
        Some(Guard { get: get_thread, set: set_thread, chosen })
    }

    thread_local! { static GUARD: std::cell::RefCell<Option<Guard>> = std::cell::RefCell::new(unsafe { begin() }); }

    pub(super) fn activate_once() { GUARD.with(|_| ()); }
    #[cfg(test)]
    pub(super) fn restore_now() { GUARD.with(|guard| drop(guard.borrow_mut().take())); }
}

#[cfg(all(target_os = "windows", feature = "cuda", not(feature = "cpu")))]
pub(super) fn activate_once() { windows::activate_once(); }

#[cfg(all(test, target_os = "windows", feature = "cuda", not(feature = "cpu")))]
pub(super) fn restore_now() { windows::restore_now(); }

#[cfg(test)]
mod tests {
    use super::*;
    fn cpu(id: u32, logical: u8, efficiency: u8, flags: u8) -> Cpu {
        Cpu { id, group: 0, logical, efficiency, flags }
    }
    #[test]
    fn highest_eligible_class_respects_affinity_and_owners() {
        let cpus = [cpu(10, 0, 0, 0), cpu(11, 1, 1, 0), cpu(12, 2, 1, 2), cpu(13, 3, 1, 6), cpu(14, 4, 1, 1)];
        assert_eq!(select(&cpus, 0, 0b11111), vec![11, 13]);
        assert_eq!(select(&cpus, 0, 0b00011), vec![11]);
        assert!(select(&cpus, 0, 0b11100).is_empty());
        assert!(select(&cpus, 1, usize::MAX).is_empty());
    }
    #[test]
    fn homogeneous_or_no_eligible_set_is_noop() {
        assert!(select(&[cpu(1, 0, 1, 0), cpu(2, 1, 1, 0)], 0, 3).is_empty());
        assert!(select(&[cpu(1, 0, 0, 0)], 0, 0).is_empty());
    }
    #[test]
    fn parking_does_not_hide_hybrid_but_never_selects_parked_high_cores() {
        // Both efficient cores are parked, but the machine is still hybrid.
        let cpus = [cpu(10, 0, 0, 1), cpu(11, 1, 0, 1), cpu(12, 2, 1, 0), cpu(13, 3, 1, 1)];
        assert_eq!(select(&cpus, 0, 0b1111), vec![12]);
        // Never fall back to low-performance CPUs when all high ones are parked.
        let cpus = [cpu(10, 0, 0, 0), cpu(11, 1, 1, 1), cpu(12, 2, 1, 1)];
        assert!(select(&cpus, 0, 0b111).is_empty());
        // An unavailable low-class CPU cannot be used to infer heterogeneity.
        let cpus = [cpu(10, 0, 0, 2), cpu(11, 1, 1, 0)];
        assert!(select(&cpus, 0, 0b11).is_empty());
        // A CPU allocated to this process is still eligible.
        let cpus = [cpu(10, 0, 0, 1), cpu(11, 1, 1, 6), cpu(12, 2, 1, 2)];
        assert_eq!(select(&cpus, 0, 0b111), vec![11]);
    }
    #[test]
    fn insufficient_high_performance_sets_leave_scheduling_unchanged() {
        assert_eq!(selection_rejection(&[]), Some("empty_selection_or_homogeneous"));
        assert_eq!(selection_rejection(&[42]), Some("insufficient_high_performance_sets"));
        assert_eq!(selection_rejection(&[42, 43]), None);
    }
}
