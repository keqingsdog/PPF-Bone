"""Subprocess entry point for optional Gmsh C API; never load it into Blender."""
from ctypes import CDLL,c_int,c_size_t,c_double,byref
from ctypes.util import find_library
from pathlib import Path
import sys, numpy as np
g=CDLL(sys.argv[3] if len(sys.argv)>3 else (find_library("gmsh") or "gmsh"))
e=c_int()
def call(n,*args):
    e.value=0
    ans=getattr(g,'gmsh'+n)(*args,byref(e))
    if e.value: raise RuntimeError(n,e.value)
    return ans
def ia(a):return (c_int*len(a))(*a)
def sa(a):return (c_size_t*len(a))(*a)
def da(a):return (c_double*len(a))(*a)
def mesh(v,f,owners,out):
    used=np.flatnonzero((owners!=0).any(1))
    call('Initialize',0,None,0,0)
    try:
        call('ModelAdd',b'cells')
        call('OptionSetNumber',b'Mesh.MeshOnlyEmpty',c_double(1))
        for c,i in enumerate(used,1):
            call('ModelAddDiscreteEntity',2,c,None,c_size_t(0))
            if c==1:
                call('ModelMeshAddNodes',2,c,sa(range(1,len(v)+1)),c_size_t(len(v)),da(v.ravel()),c_size_t(v.size),None,c_size_t(0))
            call('ModelMeshAddElementsByType',c,2,sa([c]),c_size_t(1),sa(f[i]+1),c_size_t(3))
        for i,region in enumerate(sorted(set(owners.ravel())-{0}),1):
            facets=[c if owners[j,0]==region else -c for c,j in enumerate(used,1) if region in owners[j]]
            call('ModelGeoAddSurfaceLoop',ia(facets),c_size_t(len(facets)),i)
            call('ModelGeoAddVolume',ia([i]),c_size_t(1),i)
        call('ModelGeoSynchronize')
        for key,val in [('Mesh.MeshSizeMin',0.0),('Mesh.MeshSizeMax',float(np.ptp(v,axis=0).max())/16)]:
            call('OptionSetNumber',key.encode(),c_double(val))
        call('ModelMeshGenerate',3)
        call('OptionSetNumber',b'Mesh.MshFileVersion',c_double(2.2))
        call('OptionSetNumber',b'Mesh.Binary',c_double(0))
        call('Write',str(out).encode())
    finally:
        call('Finalize')
if __name__ == "__main__":
    with np.load(sys.argv[1],allow_pickle=False) as a:
        mesh(a["v"],a["f"],a["o"],Path(sys.argv[2]))
