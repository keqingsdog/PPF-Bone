//! Trial-local acceleration additions for the temporary contact escape.

use ppf_cts_compute::{AllocLabel, Buffer, Device, Fault, Handle};

use super::scene::{Fatal, FatalResult};

#[derive(Default)]
pub(super) struct RecoveryField {
    buffer: Buffer<f32>,
    host: Vec<f32>,
    active: bool,
}

impl RecoveryField {
    /// Prepare once at the beginning of each trial after evaluating the base field.
    pub(super) fn prepare(
        &mut self,
        device: &mut impl Device,
        base: Handle,
        count: usize,
        additions: &[(u32, [f32; 3])],
    ) -> FatalResult<Handle> {
        self.active = false;
        if additions.is_empty() {
            return Ok(base);
        }

        let words = count
            .checked_mul(3)
            .filter(|&words| !base.is_none() && words == base.size as usize)
            .ok_or_else(|| {
                Fatal::invariant("PPF escape acceleration field has an invalid extent")
            })?;
        for &(vertex, acceleration) in additions {
            if vertex as usize >= count || acceleration.iter().any(|value| !value.is_finite()) {
                return Err(Fatal::invariant(format!(
                    "PPF escape acceleration addition is invalid at vertex {vertex}"
                )));
            }
        }

        self.host
            .try_reserve(words.saturating_sub(self.host.len()))
            .map_err(|error| {
                Fatal::out_of_memory(format!("PPF escape acceleration host staging: {error}"))
            })?;
        self.host.resize(words, 0.0);
        device.read(base, 0, bytemuck::cast_slice_mut(&mut self.host))?;
        for &(vertex, acceleration) in additions {
            let start = 3 * vertex as usize;
            for (value, delta) in self.host[start..start + 3].iter_mut().zip(acceleration) {
                *value += delta;
                if !value.is_finite() {
                    return Err(Fatal::invariant(format!(
                        "PPF escape acceleration sum is non-finite at vertex {vertex}"
                    )));
                }
            }
        }

        self.buffer
            .size(device, words, AllocLabel("escape.acceleration"))?;
        self.buffer.write(device, 0, &self.host)?;
        self.active = true;
        Ok(self.buffer.handle())
    }

    pub(super) fn current(&self, base: Handle) -> Handle {
        if self.active {
            self.buffer.handle()
        } else {
            base
        }
    }

    pub(super) fn free(&mut self, device: &mut impl Device) -> Result<(), Fault> {
        self.active = false;
        self.host = Vec::new();
        self.buffer.free(device)
    }
}
