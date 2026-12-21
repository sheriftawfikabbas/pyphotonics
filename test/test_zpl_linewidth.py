import unittest

import numpy as np

from pyphotonics.photoluminescence import Photoluminescence


def fwhm(energy, line):
    peak = np.argmax(line)
    half = line[peak] / 2
    lo = np.flatnonzero(line[:peak] < half)[-1]
    hi = peak + np.flatnonzero(line[peak:] < half)[0]
    left = np.interp(half, line[lo:lo + 2], energy[lo:lo + 2])
    right = np.interp(half, line[hi - 1:hi + 1][::-1], energy[hi - 1:hi + 1][::-1])
    return right - left


class ZPLLinewidthTest(unittest.TestCase):
    def test_zero_coupling_width_and_sign(self):
        gamma = 2
        ezpl = 2.0
        for resolution in (1000, 9999, 100000):  # even and odd FFT lengths
            with self.subTest(resolution=resolution):
                p = Photoluminescence.__new__(Photoluminescence)
                p.resolution = resolution
                p.max_energy = 5
                p.S_omega = np.zeros(p.max_energy * resolution)
                energy = np.arange(len(p.S_omega)) / resolution
                a, _ = p.PL(gamma, 0, ezpl)
                peak = np.argmax(a.real)
                self.assertEqual(peak, int(ezpl * resolution))
                self.assertLess(np.max(np.abs(a.imag)), 1e-12 * a.real[peak])
                self.assertGreaterEqual(np.min(a.real), -1e-12 * a.real[peak])
                width = fwhm(energy, a.real)
                expected = 2 * gamma * p.max_energy / (2 * np.pi * 1000)
                # The coarsest grid has just over three bins across the line.
                self.assertAlmostEqual(width, expected, delta=0.0002)


if __name__ == "__main__":
    unittest.main()
