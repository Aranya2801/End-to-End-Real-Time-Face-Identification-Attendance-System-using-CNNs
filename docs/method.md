# Method

This document explains how the system works and why it is built this way.
Section numbers are referenced from the code comments.

## 1. Problem setting

An attendance camera solves open-set 1:N identification on video:

- the gallery is small (tens to a few thousand people) with few images per
  person (3-10 enrollment photos),
- many faces seen by the camera are not enrolled (visitors, people from
  other sections, staff), so the system has to be able to answer "nobody",
- the same person is visible for many consecutive frames,
- errors are not symmetric. Missing someone is annoying (they get marked
  absent and complain), marking the wrong person present is worse, because
  it silently corrupts the record and is a proxy-attendance hole.

Most face attendance projects treat this as closed-set classification:
train a softmax classifier over the enrolled students and take the argmax.
That breaks on every point above. Adding a person means retraining, a
stranger is always assigned to someone, and every frame is decided on its
own. The design below follows from fixing those three things.

## 2. Pipeline

1. **Detection.** MTCNN (Zhang et al., 2016). It is old and slower than
   RetinaFace, but its weights are tiny, it runs on a CPU and it returns the
   five landmarks needed for alignment. YuNet from OpenCV is supported as a
   faster option.
2. **Alignment.** A least-squares similarity transform (Umeyama, 1991)
   maps the five detected landmarks to a fixed template, the same 112x112
   template used to train ArcFace models. Only rotation, uniform scale and
   translation are allowed, no shear, so the face shape is not distorted.
   Reflections are explicitly excluded.
3. **Embedding.** A CNN maps the aligned crop to a unit-length vector.
   Same person means high cosine similarity. Two backends are available:
   - FaceNet InceptionResnetV1 trained on VGGFace2, used as is,
   - an IResNet or MobileFaceNet trained here with a margin loss (section 3).

   At test time the embedding of the horizontally flipped crop is added
   before normalising. This costs a second forward pass and is a cheap,
   reliable improvement on most benchmarks.
4. **Tracking and pooling** (section 4).
5. **Open-set matching** (section 5).
6. **Attendance rules** (section 7).

## 3. Training the embedding network

The backbone is trained as a classifier over the training identities
(e.g. 10,575 in CASIA-WebFace) and the classifier is thrown away
afterwards. Only the embedding layer is kept, so new people are enrolled
without retraining.

With features `x` and class weights `W` both L2-normalised, the logit for
class `j` is `s * cos(theta_j)`. The heads differ in how they treat the
target class `y`:

| Head | Target logit | Reference |
|---|---|---|
| Normalised softmax | `s * cos(theta_y)` | baseline |
| CosFace | `s * (cos(theta_y) - m)` | Wang et al., 2018 |
| ArcFace | `s * cos(theta_y + m)` | Deng et al., 2019 |

The margin forces each class to occupy a tighter angular region than plain
softmax would need for correct classification, which is what makes the
embeddings separate unseen identities. When `theta + m > pi` the ArcFace
target logit would start increasing again, so in that region it falls back
to `cos(theta) - m sin(m)`, the same as the InsightFace implementation.

Backbone details that matter more than they look:

- the output block is BN, dropout, a fully connected layer on the
  flattened 7x7 map, then BN. Global average pooling would discard
  where things are in the face, which hurts noticeably for faces,
- the last BN of every residual branch is initialised to zero, so each
  block starts as an identity mapping,
- no weight decay on BN and PReLU parameters,
- light augmentation only: flips, brightness/contrast, and a random
  down-then-up resize to imitate low resolution CCTV faces. The crops are
  already aligned, so random crops or rotations would undo the alignment.

## 4. Track-level identity

A person walking towards the camera produces 10-60 frames. Some are blurred,
some are half-turned, some are partly occluded. Deciding per frame means the
worst frame can create a false match, and a person might only be identified
on a lucky frame.

Each detected face is assigned to a track with a greedy IoU tracker. The
track keeps the last 30 embeddings with a quality score per frame. Once it
has at least `min_frames` (default 3) observations, its pooled embedding is
matched against the gallery:

- **best**: the embedding from the highest-quality frame,
- **mean**: the normalised average,
- **quality**: the average weighted by per-frame quality (default).

The quality score is the geometric mean of four parts in [0, 1]: Laplacian
sharpness of the aligned crop, face size, a frontal-pose score from eye-nose
symmetry, and the detector confidence. A geometric mean is used so that one
very bad factor (heavy motion blur) pulls the score down even if the other
three are fine. This is a hand-made score. Learned quality estimates such as
SER-FIQ (Terhorst et al., 2020) or the feature norm in MagFace (Meng et
al., 2021) would probably work better and are the obvious next step.

Each track produces at most one attendance event, and the attendance
engine has a cooldown on top of that, so a person standing in front of the
camera does not create repeated records.

`faceattend/evaluation/video_ablation.py` compares the pooling options
against a single random frame, which is effectively what a per-frame system
does.

## 5. Open-set matching

Every enrolled photo is kept as a separate template. A probe is scored
against a person as the maximum cosine similarity over that person's
templates. With only a few photos per person, max handles variation between
photos (glasses on and off, different lighting) better than comparing with
the mean template. `identification.py` measures both.

The best-scoring person is accepted only if

```
best >= threshold   and   best - second_best >= margin
```

The threshold controls how often strangers are accepted. The runner-up
margin is aimed at a different error, confusing two enrolled people who
look alike (siblings, or two people whose enrollment photos were taken in
the same bad lighting). If the two best candidates are close, it is safer
to report "unknown" and let the next frames of the track decide.

The threshold should not be copied from a paper. It depends on the model,
the camera and the population. `identification.py` reports the threshold
that gives a chosen false positive identification rate (FPIR) on held-out
data, and that is the value to put in the config.

During enrollment the new photos are compared against everyone already
enrolled, and a warning is shown if they look like someone else. This
catches the common mistake of uploading the wrong person's photos.

## 6. Presentation attack detection

Two independent checks, both off by default because they need a trained
model and a decision about the acceptable false reject rate:

**Passive CNN.** The input is an 80x80 crop at 2.7 times the face box, so
the network can see the edge of a phone or a sheet of paper. It has two
small branches: one on the colour crop, one on the normalised log magnitude
spectrum of the grayscale crop. Screen replays produce moire patterns and
prints produce halftone patterns, both of which are periodic and show up as
peaks in the spectrum. The FFT branch can be switched off (`--no-fft`) to
measure what it adds. Metrics follow ISO/IEC 30107-3: APCER (attacks
accepted), BPCER (genuine faces rejected) and ACER, their mean.

**Landmark motion.** A printed photo moves rigidly. After removing the
rigid motion by aligning each frame's landmarks to the first frame with a
similarity transform, the remaining landmark movement (normalised by the
distance between the eyes) is close to zero for a photo and larger for a
real face because of blinking, expressions and small out-of-plane
rotations. This check does not stop a video replay on a phone, which
contains real face motion, so it is only useful together with the passive
model.

## 7. Attendance rules

- The first sighting of the day is the check-in. It is late if it comes
  after shift start plus the grace period. Each person can have their own
  shift; otherwise the global shift is used.
- Every later sighting moves the check-out forward, so the check-out is the
  last time the person was seen. No separate exit camera is needed.
- Sightings within the cooldown window (default 60 s) are ignored.
- Weekends and listed holidays are marked `off_day` instead of present.
- If a second camera delivers an older event late, that event becomes
  the check-in and the old check-in becomes the check-out.
- Absent, not-yet-arrived and early-leave are computed when the report is
  requested, because they depend on the current time and not on any event.

## 8. Known limitations

- The IoU tracker is fine for one or two people at a time. In a crowded
  corridor IDs will switch when people cross; ByteTrack or OC-SORT would
  be the replacement.
- MTCNN misses small faces (under about 40 px) and steep profiles. For
  ceiling-mounted CCTV a stronger detector such as RetinaFace or SCRFD is
  needed.
- Accuracy drops for people whose enrollment photos are very different from
  how the camera sees them (phone selfies vs a high-angle camera). Enrolling
  with a few frames from the actual camera helps more than anything else.
- Face recognition error rates are not equal across demographic groups
  (NIST FRVT Part 3, Grother et al., 2019). Measure FNIR and FPIR per group
  on your own population before relying on the system.

## References

- Deng, Guo, Xue, Zafeiriou. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019.
- Wang et al. CosFace: Large Margin Cosine Loss for Deep Face Recognition. CVPR 2018.
- Schroff, Kalenichenko, Philbin. FaceNet: A Unified Embedding for Face Recognition and Clustering. CVPR 2015.
- Cao et al. VGGFace2: A dataset for recognising faces across pose and age. FG 2018.
- Zhang, Zhang, Li, Qiao. Joint Face Detection and Alignment using Multi-task Cascaded Convolutional Networks. IEEE SPL 2016.
- Chen, Liu, Gao, Han. MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices. CCBR 2018.
- Umeyama. Least-squares estimation of transformation parameters between two point patterns. IEEE TPAMI 1991.
- Huang, Ramesh, Berg, Learned-Miller. Labeled Faces in the Wild. UMass Tech Report 07-49, 2007.
- Wolf, Hassner, Maoz. Face Recognition in Unconstrained Videos with Matched Background Similarity. CVPR 2011 (YouTube Faces).
- Terhorst et al. SER-FIQ: Unsupervised Estimation of Face Image Quality. CVPR 2020.
- Meng et al. MagFace: A Universal Representation for Face Recognition and Quality Assessment. CVPR 2021.
- Grother, Ngan, Hanaoka. Face Recognition Vendor Test Part 3: Demographic Effects. NISTIR 8280, 2019.
- ISO/IEC 30107-3:2017. Biometric presentation attack detection, Part 3: Testing and reporting.
