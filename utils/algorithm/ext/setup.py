import os
import sys

import yaml
from setuptools import setup
from torch.cuda import get_device_capability
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, include_paths

major, minor = get_device_capability()

ext_module_list = []
name_list = ['knn', "ShortestPath"]
print("Compute :", major, minor)

for n in name_list:
    source_list = [
        os.path.join(n, 'binding.cpp'),
        ]
    for d in ['cuda.cu', 'cpu.cpp']:
        file_path = os.path.join(n, d)
        if os.path.exists(file_path):
            source_list.append(file_path)
    print(source_list)
    extra_compile_args = dict()
    extra_compile_args['c']    = ['-O3', ]
    extra_compile_args['cxx']  = ['-O3', ]
    extra_compile_args['nvcc'] = ['-O3', '-arch=sm_{}{}'.format(major, minor)]
                    #   {
                    #       'cxx': ['-O0', '-g'],
                    #       'c':   ['-O0', '-g'],
                    #       'nvcc': ['-arch=sm_{}{}'.format(major, minor), '-O0', '-g', '-G']
                    #   }
    ext_module_list.append(
        CUDAExtension(name=n,
                      sources=source_list,
                    #   include_dirs=include_paths(),
                      extra_compile_args=extra_compile_args
                      )
    )
setup(
    name='ext',
    ext_modules=ext_module_list,
    cmdclass={
        'build_ext': BuildExtension
    })
