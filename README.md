# (Religtable Avatar Model) 

[[project page](https://github.com/liguohao96/RAM)]

RAM reconstructs relightable 3D Gaussian head avatar from monocular image.

## Change Logs

- 2026/1/14: initial commit

## Setups

- **clone**

    ```git clone https://github.com/liguohao96/RAM.git --recursive```

- **environment**

    install PyTorch, we recomand install PyTorch 2.3.0 with CUDA 12.1

    install other python packages through
    `pip install -r requirements.txt`.

- **face model**

    **FLAME**

    please first down `FLAME 2020` and `FLAME texture space` from [here](https://flame.is.tue.mpg.de/download.php) and put extracted files under `Data/FLAME2020`, the directory should be like: 
    ```
    Data/FLAME2020
    ├── female_model.pkl
    ├── FLAME_texture.npz
    ├── generic_model.pkl
    ├── male_model.pkl
    ├── tex_mean.png 
    └── ...
    ```

## Train

You could train with
```shell
python train_lam_3dgs.py configs/lam_3dgs-test.yaml --batch_size 1
```

## Acknowledgments

Thanks [LAM](https://github.com/aigc3d/LAM) for their great works.