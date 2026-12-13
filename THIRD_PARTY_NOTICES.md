# Third-party notices

## NeuroKit / Kubios-style artifact classification and MSPTDfast

`offline_processing/gp_hrv_artifacts.py` contains the interval-based adaptation
of NeuroKit's Lipponen–Tarvainen artifact classifier from the user's GP_pipeline.
The classifier functions are retained unchanged from that local source. This
project uses artifact indices only and does not invoke its peak-correction code.

`offline_processing/ppg_fiducials.py` adapts the NeuroKit-derived `MSPTDfast`
function supplied in `polar_hr_r2_v2.ipynb` (2024/v1, 8-second windows).
The reference function SHA-256 is
`1b3218fb5be8fb64fd3e0428148d55fe744c36c4d0e932fa39494b9905f2848d`.
Changes vectorize the same scalogram comparisons, validate inputs, handle
short windows and clip refinement searches at waveform boundaries. A separate
adapter pairs existing feet and peaks for optical features. The reference's
downsampling and refinement tolerance are retained, including its use of the
downsampled rate to calculate the tolerance in original waveform samples.

Reference: Charlton et al. (2024), MSPTDfast: An Efficient Photoplethysmography
Beat Detection Algorithm, https://doi.org/10.1101/2024.07.18.24310627.

Original project: https://github.com/neuropsychology/NeuroKit
Reference: Lipponen & Tarvainen (2019), https://doi.org/10.1080/03091902.2019.1640306

The NeuroKit distribution supplies the following license:

MIT License

Copyright (c) 2020, Dominique Makowski

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
