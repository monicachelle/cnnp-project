# Draft captions (edit as needed)

**Fig. 1.** PE-CSSMNet. (a) Network; sizes are channels × time steps for 128-sample inputs. Blue: complex
phase-equivariant layers; orange: complex selective state-space blocks; grey: real phase-invariant head.
(b) PE-CDSC block. (c) PE-CSSM block; all factors multiplying the state input are built from rotation-invariant
quantities. (d)-(f) Measured on the trained model (RadioML2016.10a, seed 0) for a QAM16 test signal at 18 dB
rotated by 0°, 60° and 120°: (d) input samples, (e) an internal complex feature channel, which rotates with the
input, and (f) output probabilities, which are identical.

**Fig. 2.** Classification accuracy versus SNR on (a) RadioML2016.10a, (b) RadioML2016.10b, (c) RML22 and
(d) RadioML2018.01A (2% subset). Curves: mean of three seeds; shaded bands: ±1 standard deviation. Insets
zoom into the high-SNR region (dotted rectangles). Overall accuracies are given in each panel.

PE-CSSMNet+KD: PE-CSSMNet trained with knowledge distillation (teacher: CDSCNN+aug on RadioML2016.10a, CDSCNN on RML22 and RadioML2018.01A).

**Fig. 3.** Confusion matrices on RadioML2016.10a at −4 dB (three seeds pooled, rows normalised to 100%):
(a) PE-CSSMNet, (b) CDSCNN, (c) CDSCNN with random-phase augmentation, (d) MDSCNet, (e) MAMCA, and
(f) difference PE-CSSMNet − CDSCNN in percentage points.

**Fig. 4.** t-SNE of the penultimate-layer features on the RadioML2016.10a test set (seed 0) for PE-CSSMNet
(a, b) and CDSCNN (c, d) at −4 dB and 18 dB. Silhouette scores are computed in the original feature space.

**Fig. 5.** Accuracy under a constant carrier-phase rotation φ applied to every test signal on
(a) RadioML2016.10a and (b) RadioML2016.10b (mean ± std over three seeds). PE-CSSMNet is invariant by construction.

**Fig. 6.** Accuracy under a carrier frequency offset f (cycles/sample) on (a) RadioML2016.10a and
(b) RadioML2016.10b (mean ± std over three seeds).

**Fig. 7.** Accuracy under flat and frequency-selective Rayleigh fading on (a) RadioML2016.10a and
(b) RadioML2016.10b (mean ± std over three seeds).

**Fig. 8.** Overall accuracy versus number of parameters on the four datasets; labels give FLOPs per signal
and batch-1 CPU latency (one thread).

**Fig. 9.** Design evolution of PE-CSSMNet on RadioML2016.10a (mean ± std; hollow markers: one seed).
Blue: v2b without the memory blocks and with extra multi-scale blocks. Brown: v2b trained with knowledge
distillation (teacher: CDSCNN+aug, same seed). Vertical lines: CDSCNN and MDSCNet.
