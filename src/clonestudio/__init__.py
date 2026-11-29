"""Consent-Based Face & Voice Cloning Studio.

A digital-twin studio for the verified subject only: text-to-speech in
their cloned voice and a talking-head video, with consent, visible
labelling, an inaudible watermark and signed provenance. No path in this
package clones anyone without a signed, active consent record.
"""

from .studio import Studio

__all__ = ["Studio"]
__version__ = "1.0.0"
