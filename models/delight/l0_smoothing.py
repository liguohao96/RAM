# MODIFYED FROM
# https://github.com/nrupatunga/L0-Smoothing/blob/master/src/L0_Smoothing.py
"""
File: L0_Smoothing.py
Author: Nrupatunga
Email: nrupatunga.s@byjus.com
Github: https://github.com/nrupatunga
Description: Implementation of the following paper

Paper details
Title:'Image Smoothing via L0 Gradient Minimization'
Link: http://www.cse.cuhk.edu.hk/~leojia/papers/L0smooth_Siggraph_Asia2011.pdf
"""

# https://github.com/nrupatunga/L0-Smoothing/blob/master/src/psf2otf.py
"""
File: psf2otf.py
Author: Nrupatunga
Email: nrupatunga.s@byjus.com
Github: https://github.com/nrupatunga
Description: Implementation of matlab's psf2otf

Notes: In order to understand psf2otf:

FFT does cyclic convolution. To understand what cyclic convolution is
please refer to the document below (also in the docs)
https://www.docdroid.net/YSKkZ5Y/fft-based-2d-cyclic-convolution-pdf#page=5
"""
from typing import Optional

import cv2
import numpy as np
from scipy.fftpack import fft2, ifft2


def circshift(psf: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Circular shifts

    @psf: input psf
    @shift: shifts correspoinding to each dimension
    @returns: TODO

    """
    shift = np.int32(shift)
    for i in range(shift.size):
        psf = np.roll(psf, shift[i], axis=i)

    return psf

def psf2otf(psf: np.ndarray, out_size: tuple, show_plot:
            Optional[bool] = False) -> np.ndarray:
    """Implementation of matlab's psf2otf

    @psf: point spread function
    @out_size: out size
    """
    if not np.any(psf):
        print('Input psf should not contain zeros')

    psf_size = psf.shape
    assert len(psf_size) < 3, 'Number of channels is greater than 2'
    new_psf = np.zeros(out_size, dtype=np.float32)
    new_psf[:psf_size[0], :psf_size[1]] = psf[:, :]

    psf_size = np.asarray(psf_size, dtype=np.int32)
    new_psf = circshift(new_psf, -np.floor(psf_size / 2))

    otf = np.fft.fftn(new_psf)

    if show_plot:
        surf_plot(new_psf)
        surf_plot(otf)

    return np.complex64(otf)


class L0Smoothing:

    """Docstring for L0Smoothing. """

    def __init__(self, 
                 param_lambda: Optional[float] = 2e-2,
                 param_kappa: Optional[float] = 2.0):
        """Initialization of parameters """
        self._lambda = param_lambda
        self._kappa = param_kappa
        self._beta_max = 1e5

    def run(self, img):
        """L0 smoothing imlementation"""

        S = img
        if S.ndim < 3:
            S = S[..., np.newaxis]

        N, M, D = S.shape

        beta = 2 * self._lambda

        psf = np.asarray([[-1, 1]])
        out_size = (N, M)
        otfx = psf2otf(psf, out_size)
        psf = np.asarray([[-1], [1]])
        otfy = psf2otf(psf, out_size)

        Normin1 = fft2(np.squeeze(S), axes=(0, 1))
        Denormin2 = np.square(abs(otfx)) + np.square(abs(otfy))
        if D > 1:
            Denormin2 = Denormin2[..., np.newaxis]
            Denormin2 = np.repeat(Denormin2, 3, axis=2)

        while beta < self._beta_max:
            Denormin = 1 + beta * Denormin2

            h = np.diff(S, axis=1)
            last_col = S[:, 0, :] - S[:, -1, :]
            last_col = last_col[:, np.newaxis, :]
            h = np.hstack([h, last_col])

            v = np.diff(S, axis=0)
            last_row = S[0, ...] - S[-1, ...]
            last_row = last_row[np.newaxis, ...]
            v = np.vstack([v, last_row])

            grad = np.square(h) + np.square(v)
            if D > 1:
                grad = np.sum(grad, axis=2)
                idx = grad < (self._lambda / beta)
                idx = idx[..., np.newaxis]
                idx = np.repeat(idx, 3, axis=2)
            else:
                grad = np.sum(grad, axis=2)
                idx = grad < (self._lambda / beta)

            h[idx] = 0
            v[idx] = 0

            h_diff = -np.diff(h, axis=1)
            first_col = h[:, -1, :] - h[:, 0, :]
            first_col = first_col[:, np.newaxis, :]
            h_diff = np.hstack([first_col, h_diff])

            v_diff = -np.diff(v, axis=0)
            first_row = v[-1, ...] - v[0, ...]
            first_row = first_row[np.newaxis, ...]
            v_diff = np.vstack([first_row, v_diff])

            Normin2 = h_diff + v_diff
            # Normin2 = beta * np.fft.fft2(Normin2, axes=(0, 1))
            Normin2 = beta * fft2(Normin2, axes=(0, 1))

            FS = np.divide(np.squeeze(Normin1) + np.squeeze(Normin2),
                           Denormin)
            # S = np.real(np.fft.ifft2(FS, axes=(0, 1)))
            S = np.real(ifft2(FS, axes=(0, 1)))
            if False:
                S_new = S * 256
                S_new = S_new.astype(np.uint8)
                cv2.imshow('L0-Smooth', S_new)
                cv2.waitKey(0)

            if S.ndim < 3:
                S = S[..., np.newaxis]
            beta = beta * self._kappa

        return S


if __name__ == "__main__":
    img_path = './images/pflower.jpg'
    img = cv2.imread(img_path)
    S = L0Smoothing(img_path, param_lambda=0.01).run()
    S = np.squeeze(S)
    S = np.clip(S, 0, 1)
    S = S * 255
    S = S.astype(np.uint8)
    out = np.hstack((img, S))
    cv2.imshow('L0-Smooth-Output', out)
    cv2.imwrite('output_python.png', out)
    cv2.waitKey(0)