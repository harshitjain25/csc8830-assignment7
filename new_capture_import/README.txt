CSC 8830 Assignment 7 | NEW stereo checkerboard photos (10 pairs)

Folder contents:
calibration_new/left/left_01.jpg ... left_10.jpg     Google Pixel camera
calibration_new/right/right_01.jpg ... right_10.jpg  iPhone camera
pair_mapping.csv             Original filenames, order, and checkerboard detection
pairs_contact_sheet.jpg     Visual side-by-side check for all ten pairs

Pairs were assigned in chronological filename sequence and checked visually for similar rig positions and checkerboard appearances. No original EXIF capture timestamps were available in the uploaded copies. Matching by scene appearance is not proof of precise synchronization, and phones must have stayed rigid relative to one another.

Checkerboard: 9 x 6 inner corners (10 x 7 squares)
Physical square size stated by user: 38.1 mm (1.5 inches), verify against actual monitor display at capture
Physical active lens-center baseline stated by user: approximately 203.2 mm (20.32 cm)
Use physical baseline only as a reasonableness check. Stereo calibration must estimate T; do not hardcode 203.2 mm to force the result.

DO NOT mix these ten new pairs with earlier seven pairs in one calibration unless the phones had precisely the same relative pose across the two capture sessions.

To use these new photos in the Mac project:
1. Unzip the archive outside the project to inspect the contact sheet.
2. In your project directory, BACK UP the previous calibration folder (including old parameter .npz):
     mv calibration calibration_old_7pairs
3. Copy the unzipped calibration_new directory into your project root.
4. Rename it so calibrate_stereo.py can read calibration/left and calibration/right:
     mv calibration_new calibration
5. Run:
     source venv/bin/activate
     python calibrate_stereo.py

CAUTION: Do not trust measurements until the new run has good stereo RMS, small rectified vertical mismatch, physically plausible camera separation, and stable per-pair geometry. 10 pairs is an improvement, but more diverse poses may still be needed. Keep the saved old reports for comparison.
