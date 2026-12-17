"""StereoGraft: training-free stereo video generation and video-to-stereo conversion with a frozen video model.

A frozen text-to-video model samples the left view as usual. Early in sampling, depth is estimated from the
left view's clean prediction, the left latent is shifted by whole latent cells to form the right view
(branch), and the right view is refreshed from the left at a few later steps while acting as the donor of
its own disocclusions (donor chain).

Backbones: :mod:`stereograft.backends.wan21` (Wan 2.1 T2V-1.3B) and :mod:`stereograft.backends.ltx23`
(LTX-2.3 22B). Command-line entry points: ``stereograft-t2s`` and ``stereograft-v2s``.
"""

__version__ = "0.1.0"
