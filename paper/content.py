"""Text of the paper. Inline markup understood by build_paper.py:
[[c:key1,key2]] citation, <i>..</i>, <b>..</b>, <sub>..</sub>, <sup>..</sup>.
Every number in the tables comes from results_diffusion/final/tables.md (commit 0e27737)."""

TITLE = "Residual correction and clear-observation reuse for multitemporal cloud removal in Sentinel-2 imagery"
RUNNING = "Residual correction and clear-observation reuse for multitemporal cloud removal … ("

ABSTRACT = (
    "Clouds hide many optical satellite observations, and multitemporal cloud removal networks still "
    "leave a systematic error under dense cloud while reconstructing scenes for which a cloud-free acquisition is "
    "already among their inputs. This paper improves a pretrained model, UnCRtainTS, without "
    "retraining it. A residual correction head (6.7 million parameters) receives the frozen prediction, "
    "three dates of Sentinel-1 and Sentinel-2 imagery and their cloud masks, and predicts a per-pixel correction "
    "under cloud and a per-band radiometric offset elsewhere. A copy rule returns an input date unchanged when a "
    "recomputed s2cloudless mask finds it cloud-free, and the mean of five pretrained models replaces the single "
    "base prediction. On the official SEN12MS-CR-TS test protocol (five regions, 3,716 patches, three "
    "training runs) the root mean square error falls from 0.0512 to 0.0398±0.0006, 22% below UnCRtainTS "
    "and 12% below the strongest baseline assembled from the same components; the 95% bootstrap interval over "
    "regions of interest excludes zero. On patches without any clear input, the strict cloud removal task, the "
    "error falls from 0.0619 (UnCRtainTS) and 0.0594 (ensemble) to 0.0509, by 18% and 14%. Terrain covariates and flip averaging gave no measurable gain, the improvement is uneven across "
    "regions, and structural similarity does not improve."
)

KEYWORDS = ["Cloud removal", "Deep learning", "Ensemble learning", "Multitemporal fusion", "Remote sensing",
            "Residual learning", "Sentinel-2"]
OLD_KEYWORDS = ["Cloud removal", "Diffusion generative models", "Graph neural networks", "Internet of Things",
                "Precision agriculture", "Remote sensing data fusion", "Spatiotemporal modeling"]

# ("h1", text) ("h2", text) ("p", text) ("eq", text, number) ("fig", file, caption) ("tab", caption, widths, rows, opts)
BODY = [
    ("h1", "1.", "INTRODUCTION"),
    ("p", "Multispectral imagery from the Sentinel-2 mission [[c:sentinel2]] is a primary data source for crop monitoring, "
          "land-cover mapping and yield forecasting [[c:weiss]]. Its usefulness is limited by the atmosphere: on average "
          "clouds cover about two thirds of the Earth's surface [[c:king2013]], and about half of all optical observations "
          "acquired from space are affected by haze or clouds [[c:sen12mscrts]]. For applications that depend on dense time "
          "series, such as tracking crop development through a growing season, gaps of several weeks are common, and "
          "reconstructing the missing surface information has been a long-standing problem of remote sensing "
          "[[c:shen2015]]. Synthetic aperture radar, in particular Sentinel-1 [[c:sentinel1]], observes the surface through "
          "clouds, but it measures structure and moisture rather than reflectance, so it can guide an optical reconstruction "
          "but cannot replace it [[c:xiong]]."),
    ("p", "Deep learning methods for cloud removal first addressed single-date reconstruction with radar guidance. A deep "
          "residual network that fuses Sentinel-1 and Sentinel-2 data [[c:dsen2cr]], a globally sampled data set for this "
          "task [[c:ebel2021]] and several adversarial approaches [[c:gao2020]], [[c:darbagh]] established the fusion of radar "
          "and optical data as the standard formulation; a survey of this line of work is given in [[c:xiong]]. Later models "
          "refined the fusion itself, with hierarchical spectral and structural preservation [[c:hs2p]], transformer blocks "
          "[[c:formercr]] and unified spatial-spectral residual learning [[c:wang2023]]."),
    ("p", "A single cloudy image contains no optical information under thick cloud, so multitemporal methods use several "
          "acquisitions of the same site. The SEN12MS-CR-TS data set [[c:sen12mscrts]] provides 30 co-registered dates of "
          "Sentinel-1 and Sentinel-2 per site and is the usual benchmark. Models proposed for it and for similar data account "
          "for ground changes between dates [[c:gao2021]], translate a cloudy sequence into a cloud-free one [[c:utilise]], "
          "[[c:useqnet]], or exchange information between the temporal and the spatial dimension [[c:xu2025]]. UnCRtainTS "
          "[[c:uncrtaints]] combines an attention-based temporal encoder with a prediction of multivariate uncertainty and is a "
          "widely used reference model. Recent work models land-cover change explicitly [[c:camtcr]], reconstructs with a "
          "reference image and a bounded residual [[c:tcmcr]], or treats the task as time-series imputation [[c:cosmdiff]]. "
          "An earlier study by the authors applied multimodal fusion to the reconstruction of vegetation indices for yield "
          "forecasting [[c:baluk]]."),
    ("p", "Diffusion models are the most active recent direction. They have been applied to Sentinel-2 images and to "
          "sequences of inputs [[c:ddpmcr]], [[c:seqdiff]], made faster by efficient conditional designs [[c:diffcr]], split into pixel-space "
          "and latent-space stages [[c:idfcr]], combined with a reference reconstruction [[c:decr]], "
          "reformulated as mean-reverting processes [[c:emrdm]] and conditioned on radar data [[c:chen2025]], [[c:hu2025]], "
          "[[c:dmdiff]]. These models improve perceptual quality, but each requires training a large generative network from "
          "scratch and iterative sampling at inference."),
    ("p", "Cloud masks enter this problem twice: they tell a model which pixels to trust, and benchmark protocols use them to "
          "select the reference image. Comparisons of cloud detectors for Sentinel-2 show that the algorithms disagree, in "
          "particular on thin clouds and bright surfaces [[c:cmix]], [[c:tarrio]], [[c:baetens]], and improved "
          "detectors and reference data sets are still being developed [[c:fmask4]], [[c:cloudsen12]], [[c:kappamask]]. The mask that defines the "
          "evaluation target therefore deserves the same attention as the model."),
    ("p", "Three gaps follow from this literature. First, progress is pursued almost exclusively through new architectures "
          "trained from scratch; whether an existing, already trained model can be improved cheaply after training has "
          "received little attention. Second, the standard multitemporal protocol selects as target the least cloudy date of "
          "the series, which can be one of the input dates or another cloud-free date. Published scores average over these "
          "situations, although a network is not needed where a clear input exists. Third, gains are usually reported as "
          "single numbers, without variation over training runs and without tests that respect the spatial dependence between "
          "patches of the same site."),
    ("p", "This paper addresses these gaps by improving an existing method rather than proposing a new architecture. The "
          "pretrained UnCRtainTS model is kept frozen and three inexpensive components are added: (i) a residual correction "
          "head, a compact network that corrects the frozen prediction under cloud and applies a per-band radiometric offset "
          "elsewhere; (ii) a copy rule that returns an input date unchanged when recomputed cloud masks find it cloud-free; "
          "and (iii) the mean of five pretrained models as the base prediction at inference, without retraining the head. "
          "The contribution lies in these components and in their evaluation, not in the base model. On the official test "
          "protocol the method lowers the root mean square error (RMSE) from 0.0512 to 0.0398, and the evaluation separates "
          "the patches by the availability of a clear input, reports three training runs and tests the differences with a "
          "bootstrap over sites. Two negative results are also reported: terrain covariates and test-time flip averaging "
          "did not help."),

    ("h1", "2.", "THE PROPOSED METHOD"),
    ("h2", "2.1.  Overview"),
    ("p", "Figure 1 shows the pipeline. The inputs are three dates of Sentinel-2 top-of-atmosphere reflectance "
          "<i>X</i><sub>1</sub>, <i>X</i><sub>2</sub>, <i>X</i><sub>3</sub> (13 bands each, scaled to [0, 1]), the "
          "co-registered Sentinel-1 backscatter <i>S</i><sub>1</sub>, <i>S</i><sub>2</sub>, <i>S</i><sub>3</sub> (VV and VH) "
          "and a binary cloud and shadow mask <i>m</i><sub><i>t</i></sub> for every date, produced by the rule-based cloud and cloud shadow detection of the UnCRtainTS data loader. The output is one cloud-free "
          "image <i>Ŷ</i> of 13 bands. The frozen base model produces a first estimate <i>B</i>; the correction head "
          "refines it; the copy rule replaces the result where an input is already cloud-free. Only the head is trained."),
    ("fig", "fig1_pipeline.png", 2520, 1080, "Figure 1. Pipeline of the proposed method: a frozen UnCRtainTS ensemble gives the "
            "base prediction, a trained head corrects it, and a copy rule returns a cloud-free input date unchanged"),
    ("h2", "2.2.  Base prediction"),
    ("p", "The base prediction is the mean image predicted by UnCRtainTS [[c:uncrtaints]]; its predicted uncertainty is not "
          "used. The authors of that model released five checkpoints from independent training runs with the same loss and training settings (named diagonal_1 to diagonal_5; the first uses 16 attention heads and the others one). Averaging "
          "independently trained networks is a standard way to reduce the variance of a prediction [[c:ganaie]], so the base "
          "is defined as:"),
    ("eq", "<i>B</i> = (1/<i>K</i>) Σ<sub><i>k</i>=1…<i>K</i></sub> <i>f</i><sub><i>k</i></sub>(<i>X</i><sub>1:3</sub>, <i>S</i><sub>1:3</sub>)", 1),
    ("p", "where <i>f</i><sub><i>k</i></sub> is the <i>k</i>-th pretrained model. The head is trained with <i>K</i> = 1 (the first "
          "checkpoint) and applied with <i>K</i> = 5. The predictions of all models are computed once and stored, so the "
          "ensemble adds no cost to the training of the head."),
    ("h2", "2.3.  Residual correction head"),
    ("p", "The head receives a tensor of 69 channels: the three optical dates (39 channels), one plane per date holding its "
          "cloud fraction (3), the three radar dates (6), three terrain covariates with a validity flag (4), the base "
          "prediction (13), the three cloud and shadow masks (3) and a blend mask <i>M</i> (1). The blend mask is the cloud "
          "and shadow mask of the least cloudy input date, dilated by two pixels; it marks the pixels for which no clear "
          "observation is available in the best input. All four mask channels and the cloud fractions come from the data loader masks <i>m</i><sub><i>t</i></sub>, which include shadow; the s2cloudless masks of section 2.4 detect cloud only, are not an input of the head and serve the copy rule alone. Taking the mask of a single date is a design choice that was not compared with the intersection of the three masks: outside <i>M</i> the base prediction is kept up to a constant shift per band, and inside <i>M</i> the head sees all three dates and can use pixels that are clear in another one. The terrain covariates are elevation, slope and a topographic "
          "wetness proxy derived from the Shuttle Radar Topography Mission elevation model [[c:srtm]], standardized per patch."),
    ("p", "The network is a U-Net [[c:unet]] with four resolution levels of 48, 96, 144 and 192 channels. Each level consists "
          "of a residual block with group normalization, SiLU activations and a squeeze-and-excitation gate [[c:senet]], "
          "strided convolutions for downsampling and nearest-neighbor upsampling followed by a convolution. It has 6.68 "
          "million parameters. The network is a deterministic regressor and gives the correction in one forward pass. The last convolution is "
          "initialized with zeros, so training starts from the base prediction shifted by the mean residual."),
    ("p", "The head has two outputs of 13 channels each: a per-pixel correction <i>R</i> and a second map whose mean over the pixels "
          "of the patch gives one offset per band, <i>o</i> (13 values, constant over the patch). They are combined with the blend mask:"),
    ("eq", "<i>Z</i> = <i>M</i> ⊙ <i>R</i> + (1 − <i>M</i>) ⊙ <i>o</i>", 2),
    ("eq", "<i>Ŷ</i> = clip(<i>B</i> + <i>μ</i> + <i>σ</i> ⊙ <i>Z</i>, 0, 1)", 3),
    ("p", "where ⊙ is the element-wise product and <i>μ</i>, <i>σ</i> are the per-band mean and standard deviation of the "
          "residual <i>Y</i> − <i>B</i> on the training set, with <i>Y</i> the target image. Under the blend mask the head "
          "is free to change every pixel. Outside it, where the best input date is clear, the head can only shift each band "
          "by a constant, which corrects the global radiometric difference between acquisition dates without altering "
          "spatial detail."),
    ("p", "The head is trained by regression on the standardized residual <i>Z</i>* = (<i>Y</i> − <i>B</i> − <i>μ</i>)/<i>σ</i> "
          "with an absolute-error term over all pixels and bands and a gradient term under the mask:"),
    ("eq", "<i>L</i> = mean(|<i>Z</i> − <i>Z</i>*|) + <i>λ</i> <i>L</i><sub>grad</sub>", 4),
    ("eq", "<i>L</i><sub>grad</sub> = mean(<i>W</i><sub>x</sub> ⊙ |∂<sub>x</sub><i>R</i> − ∂<sub>x</sub><i>Z</i>*|) + mean(<i>W</i><sub>y</sub> ⊙ |∂<sub>y</sub><i>R</i> − ∂<sub>y</sub><i>Z</i>*|)", 5),
    ("p", "where ∂<sub>x</sub> and ∂<sub>y</sub> are horizontal and vertical finite differences and <i>W</i><sub>x</sub>, "
          "<i>W</i><sub>y</sub> equal one for pairs of neighboring pixels that both lie inside <i>M</i> and zero otherwise. Both means run over all pairs of neighboring pixels of the patch, not only over the pairs inside <i>M</i>, so the weight of the gradient term grows with the cloudy area. "
          "The gradient term counters the smoothing that an absolute-error loss produces under cloud; <i>λ</i> = 1 is used. "
          "Cloud masks contain false positives, so for half of the training samples random smooth regions covering up to 20% "
          "of the patch are added to the mask of the least cloudy date. The target in those regions is not cloud, which "
          "teaches the head to keep a flagged pixel that looks clear."),
    ("h2", "2.4.  Copy rule"),
    ("p", "Let <i>c</i><sub><i>t</i></sub> be the fraction of pixels of input date <i>t</i> that the s2cloudless detector "
          "flags as cloud. If an input date is entirely clear, it is returned unchanged:"),
    ("eq", "<i>Ŷ</i> = <i>X</i><sub><i>t</i>*</sub> if <i>c</i><sub><i>t</i>*</sub> = 0, with <i>t</i>* = argmin<sub><i>t</i></sub> <i>c</i><sub><i>t</i></sub>", 6),
    ("p", "The earliest date is taken in case of ties, and (3) is used otherwise. The masks are recomputed from the 13 bands "
          "of each input with the public s2cloudless detector, one of the algorithms evaluated in [[c:cmix]], with a "
          "probability threshold of 0.4, averaging over 4 pixels and dilation by 2 pixels, so the rule needs no information "
          "beyond the inputs. The rule reflects a property of the task: when the scene was observed without cloud, the "
          "observation is better than any reconstruction of it."),

    ("h1", "3.", "METHOD"),
    ("h2", "3.1.  Data"),
    ("p", "All experiments use SEN12MS-CR-TS [[c:sen12mscrts]]. Each sample is a patch of 256×256 pixels at 10 m resolution "
          "with 30 dates of Sentinel-1 (two polarizations) and Sentinel-2 level-1C data (13 bands) from 2018. The "
          "preprocessing of the public UnCRtainTS loader is kept, which scales reflectance to [0, 1]. The head is trained on "
          "4,945 patches from the official training split of three regions (America 1,695, Africa 1,499, Asia East 1,751) "
          "and validated on 737 patches from the validation split of the same regions. It is tested on the complete "
          "official test split of five regions: 3,716 patches from 13 regions of interest (ROIs), of which America and "
          "Africa contribute 508 each, Asia East 810, Asia West 300 and Europe 1,590. Europe and Asia West are not seen by "
          "the head during training; the frozen base model was trained by its authors on all regions."),
    ("h2", "3.2.  Evaluation protocol"),
    ("p", "The official UnCRtainTS test protocol is followed. The inputs are the first three dates of each series, and the "
          "target is the date with the lowest s2cloudless cloud fraction among all 30 dates, as selected by the published "
          "code from precomputed statistics. Applied to the public checkpoint, this protocol gives an RMSE of 0.0512, which "
          "reproduces the published value of 0.051 [[c:uncrtaints]]."),
    ("p", "The protocol has a consequence that is rarely stated. When an input date has a cloud fraction of zero, the "
          "target also has a cloud fraction of zero, and it is either that input or, if several dates of the series are "
          "clear, another clear date chosen by the sort order of the implementation. The test patches therefore fall into "
          "three groups: (a) the target is one of the inputs (805 patches, 21.7%); (b) an input is clear but the target is "
          "another clear date (492 patches, 13.2%); and (c) no input is clear (2,419 patches, 65.1%). Groups (b) and (c) "
          "together are called target-absent patches below (2,911 patches); only group (c) is cloud removal in the strict sense. The recomputed masks used by the copy rule and the "
          "precomputed statistics of the protocol identify nearly the same clear input acquisitions: 1,738 against 1,735 of the 11,148 input dates of the five "
          "test regions. A clear input is present in 1,266 patches: the 492 of group (b) and 774 of group (a). In the other 31 patches of group (a) the target is an input that is not entirely cloud-free, so the copy rule does not apply to them."),
    ("p", "Four metrics are computed per patch with the UnCRtainTS evaluation code and averaged: RMSE, peak signal-to-noise "
          "ratio (PSNR), structural similarity (SSIM) [[c:ssim]] and spectral angle (SAM, in degrees) [[c:sam]]. PSNR is "
          "reported on target-absent patches only, because an exact copy has an unbounded PSNR and distorts the mean."),
    ("h2", "3.3.  Training and implementation"),
    ("p", "Table 1 lists the settings. The head is trained three times with different random seeds, each time on full patches "
          "of 256 pixels with a batch size of 8. The validation error "
          "reaches its minimum after 5 to 10 epochs in every run and rises afterwards, so the checkpoint with the lowest "
          "validation RMSE is kept. One epoch takes about 13 minutes on a laptop graphics card with 6 GB of memory (NVIDIA RTX 2060), so the "
          "selected checkpoint is reached after about one to two hours of training. At inference on the same card, one patch "
          "takes 0.09 s for one UnCRtainTS model, 0.45 s for the five models and 0.10 s for the head; the s2cloudless "
          "masks of the three input dates take 1.5 s on one processor core and are the slowest step; they are computed independently for each acquisition, so the computation can be distributed over cores."),
    ("tab", "Table 1. Settings of the correction head", [3300, 5488], [
        ["Setting", "Value"],
        ["Input channels / output channels", "69 / 26 (13 correction, 13 offset)"],
        ["Channels per resolution level", "48, 96, 144, 192"],
        ["Parameters", "6.68 million"],
        ["Optimizer / learning rate", "AdamW / 2×10⁻⁴, constant"],
        ["Batch size / patch size", "8 / 256 pixels (full patch)"],
        ["Epochs / validation", "at most 40 / every 5 epochs, lowest validation RMSE kept"],
        ["Weight averaging", "exponential moving average, decay 0.999"],
        ["Gradient clipping / precision", "norm 1.0 / mixed (16-bit)"],
        ["Loss", "absolute error + gradient term (4), (5), λ = 1"],
        ["Augmentation", "flips, rotations by 90°, mask noise (probability 0.5)"],
        ["Blend mask dilation", "2 pixels"],
        ["Training / validation / test patches", "4,945 / 737 / 3,716"],
    ], {"align": ["left", "left"]}),
    ("h2", "3.4.  Compared methods and statistical analysis"),
    ("p", "The method is compared with the single UnCRtainTS model, with the mean of its five released models, and with both "
          "followed by the copy rule. The last of these, the ensemble with the copy rule, is the strongest baseline that can "
          "be assembled without training and isolates the contribution of the head. Results of the head are given as mean "
          "and standard deviation over the three runs."),
    ("p", "Differences between methods are tested on the per-patch RMSE, with the error of the method averaged over its runs. "
          "Patches of one ROI are neighbors and are not independent, so the 95% confidence interval of the mean difference "
          "is obtained by a bootstrap [[c:efron]] that resamples whole ROIs (13 ROIs, 10,000 replicates). The Wilcoxon "
          "signed-rank test [[c:wilcoxon]] over patches is reported as a secondary check. The choice between applying the "
          "head trained on one model to the ensemble and retraining the head on the ensemble was made on the validation "
          "split, not on the test split."),

    ("h1", "4.", "RESULTS AND DISCUSSION"),
    ("h2", "4.1.  Overall accuracy"),
    ("p", "Table 2 gives the main results. The proposed method reaches an RMSE of 0.0398±0.0006 over all test patches, "
          "against 0.0512 for UnCRtainTS (22% lower) and 0.0453 for the strongest baseline (12% lower). For orientation, "
          "returning the least cloudy input unchanged gives 0.0786. On target-absent patches the RMSE falls from 0.0596 "
          "(UnCRtainTS) and 0.0575 (strongest baseline) to 0.0504, the PSNR rises by 1.1 dB and 0.94 dB respectively, and "
          "the spectral angle falls by 1.1 and 1.4 degrees. The spread over training runs is an order of magnitude smaller "
          "than the gain."),
    ("p", "Structural similarity behaves differently. Over all patches the method reaches 0.872, between UnCRtainTS (0.866) "
          "and the strongest baseline (0.876); on target-absent patches it is 0.838, slightly below the ensemble without the copy "
          "rule (0.848). Two effects are involved. In group (b) the copy rule returns one clear date, whereas the ensemble combines three "
          "dates and is closer to the target, which is a different clear date (SSIM 0.872 against 0.903, spectral angle 9.0 "
          "against 7.9 degrees); this is why the copy rule alone lowers the scores on target-absent patches. In group (c), "
          "which the copy rule leaves untouched, the head lowers SSIM slightly, from 0.837 to 0.831, while the spectral "
          "angle falls from 12.7 to 11.0 degrees. The head reduces the radiometric error of the reconstruction but does not "
          "add spatial detail."),
    ("tab", "Table 2. Accuracy on the official test protocol (five regions, 3,716 patches; TA: the 2,911 target-absent patches, whose "
            "target is not an input). Mean ± standard deviation over three training runs where a head is trained",
     [2468, 1150, 620, 920, 1150, 980, 620, 880], [
        ["Method", "RMSE", "SSIM", "SAM", "TA RMSE", "TA PSNR", "TA SSIM", "TA SAM"],
        ["UnCRtainTS, one model", "0.0512", "0.866", "10.21", "0.0596", "25.57", "0.842", "11.76"],
        ["UnCRtainTS, ensemble of five", "0.0489", "0.872", "10.22", "0.0574", "25.80", "0.848", "11.87"],
        ["One model + copy rule", "0.0469", "0.872", "9.41", "0.0596", "25.56", "0.837", "11.95"],
        ["Ensemble + copy rule", "0.0453", "0.876", "9.49", "0.0575", "25.75", "0.842", "12.06"],
        ["Head on one model + copy rule", "0.0416±0.0007", "0.869", "8.45±0.02", "0.0527±0.0009", "26.40±0.08", "0.834", "10.68±0.02"],
        ["Proposed (head on ensemble + copy rule)", "0.0398±0.0006", "0.872", "8.42±0.06", "0.0504±0.0008", "26.69±0.08", "0.838", "10.66±0.08"],
    ], {"size": 16, "bold_last": True}),
    ("h2", "4.2.  Where the gain comes from"),
    ("p", "Table 3 separates the patches by the availability of a clear input and by region. In group (a), where the target "
          "is one of the inputs, the neural models have an RMSE of about 0.02 for a scene they could have copied, and the "
          "copy rule removes this error almost entirely; the remainder comes from the 31 patches of this group whose target is an input that is not entirely cloud-free, "
          "to which the copy rule does not apply; there the head is worse than the base model (0.035 against 0.023), which "
          "is why the proposed method scores 0.0014 in group (a) against 0.0009 for the strongest baseline. In group (b), where an input is clear but the target is a different clear date, all methods with "
          "the copy rule score 0.0483: the remaining error is the real change of the surface between two cloud-free "
          "acquisitions, which no cloud removal method is asked to predict. In group (c), where no input is clear and the "
          "task is cloud removal in the strict sense, the error falls from 0.0619 for UnCRtainTS and 0.0594 for the ensemble "
          "to 0.0509, a reduction of 14% against the ensemble. The head and the copy rule thus act on disjoint sets of "
          "patches. Of the total reduction from 0.0512 to 0.0398, the copy rule and the ensemble together account for "
          "about half (0.0512 to 0.0453) and the head for the other half."),
    ("p", "By region, the largest gains are in Africa and Europe. In America the gain comes from the copy rule alone, because "
          "489 of its 508 test patches have a clear input. Europe is the hardest region for every method and was not seen by "
          "the head during training; its RMSE falls from 0.0689 to 0.0529."),
    ("tab", "Table 3. RMSE by patch group and by region. Groups: (a) the target is an input, (b) an input is clear but is not "
            "the target, (c) no input is clear",
     [2428, 780, 780, 900, 780, 780, 780, 780, 780], [
        ["Method", "(a) n=805", "(b) n=492", "(c) n=2,419", "America", "Africa", "Asia East", "Asia West", "Europe"],
        ["UnCRtainTS, one model", "0.0209", "0.0484", "0.0619", "0.0301", "0.0374", "0.0414", "0.0431", "0.0689"],
        ["UnCRtainTS, ensemble of five", "0.0182", "0.0477", "0.0594", "0.0287", "0.0351", "0.0416", "0.0416", "0.0650"],
        ["One model + copy rule", "0.0010", "0.0483", "0.0619", "0.0188", "0.0311", "0.0412", "0.0433", "0.0645"],
        ["Ensemble + copy rule", "0.0009", "0.0483", "0.0594", "0.0188", "0.0294", "0.0413", "0.0422", "0.0614"],
        ["Head on one model + copy rule", "0.0014", "0.0483", "0.0536", "0.0190", "0.0202", "0.0402", "0.0423", "0.0562"],
        ["Proposed", "0.0014", "0.0483", "0.0509", "0.0189", "0.0190", "0.0398", "0.0409", "0.0529"],
    ], {"size": 16, "bold_last": True}),
    ("h2", "4.3.  Statistical significance and variation between sites"),
    ("p", "Table 4 gives the paired comparison of the proposed method with each baseline. Every confidence interval excludes "
          "zero, including the comparison with the strongest baseline on target-absent patches (mean difference −0.0071, interval "
          "−0.0115 to −0.0033). The Wilcoxon test rejects equality with <i>p</i> below 10<sup>−130</sup> in all eight "
          "comparisons; it treats patches as independent and is therefore optimistic, which is why the interval over ROIs "
          "is the primary evidence. The share of improved patches against the baselines with the copy rule is near 50% over "
          "all patches because about one third of the patches are identical copies in both methods."),
    ("tab", "Table 4. Paired comparison of the proposed method with the baselines on per-patch RMSE (method minus baseline). "
            "Interval: 95%, bootstrap over 13 ROIs. Relative: mean difference divided by the mean RMSE of the baseline. Improved: share of patches with a lower RMSE than the baseline",
     [2700, 1150, 1250, 1788, 950, 950], [
        ["Baseline", "Patches", "Mean difference", "95% interval", "Relative", "Improved"],
        ["UnCRtainTS, one model", "all", "−0.0114", "[−0.0186, −0.0061]", "−22.3%", "76%"],
        ["", "target-absent", "−0.0092", "[−0.0152, −0.0041]", "−15.4%", "70%"],
        ["UnCRtainTS, ensemble of five", "all", "−0.0091", "[−0.0140, −0.0051]", "−18.7%", "75%"],
        ["", "target-absent", "−0.0070", "[−0.0115, −0.0032]", "−12.2%", "70%"],
        ["One model + copy rule", "all", "−0.0071", "[−0.0118, −0.0029]", "−15.1%", "48%"],
        ["", "target-absent", "−0.0091", "[−0.0151, −0.0040]", "−15.3%", "62%"],
        ["Ensemble + copy rule", "all", "−0.0055", "[−0.0090, −0.0023]", "−12.1%", "48%"],
        ["", "target-absent", "−0.0071", "[−0.0115, −0.0033]", "−12.3%", "62%"],
    ], {"size": 18}),
    ("p", "The gain is not uniform across sites, as Figure 2 shows for the target-absent patches of each ROI. The error falls in 10 "
          "of 13 ROIs, by 1% to 38%. One African ROI (2017/140) improves by 38% and accounts for about a quarter of the total "
          "gain on target-absent patches; the five European ROIs improve by 8% to 23%. One ROI in America is unchanged because all of "
          "its target-absent patches have a clear input. Two ROIs become worse: America 1970/132 by 2.6% (42 target-absent patches) and "
          "Africa 2017/32 by about 41%, where only 15 patches are target-absent. Leaving out one ROI at a time, the gain over "
          "the strongest baseline on target-absent patches stays between 9.9% and 13.1%; the lowest value is obtained without "
          "Africa 2017/140 (mean difference −0.0057), so the result does not rest on a single site."),
    ("fig", "fig2_per_roi.png", 2520, 1060, "Figure 2. RMSE on target-absent patches for each test ROI: strongest baseline against "
            "the proposed method (mean of three runs); n is the number of target-absent patches"),
    ("h2", "4.4.  Ablation"),
    ("p", "Table 5 isolates the components. The ensemble lowers the error of the single model on its own (0.0512 to 0.0489), "
          "and the copy rule does so as well (0.0512 to 0.0469). The head without the copy rule gives the lowest error on "
          "target-absent patches (0.0497) but only 0.0467 over all patches, because in group (a) its RMSE is 0.036: a "
          "network cannot match an exact copy, and the head is in fact worse there than the base model (0.018), since it "
          "was trained to correct cloudy scenes. The copy rule costs a little in group (b), where the head alone reaches 0.0439 "
          "against 0.0483, and gains far more in group (a). Applying the head trained on one model to the ensemble lowers "
          "the RMSE of every run, on average from 0.0416 to 0.0398, at no training cost. Retraining the head on the ensemble gives "
          "0.0394±0.0007 on the test split, within the variation between runs, and is worse on the validation split "
          "(0.0197±0.0002 against 0.0192±0.0001); the simpler variant was therefore chosen. A possible explanation, not tested "
          "here, is that the base model was trained on the scenes the head learns from, and the mean of five such models fits "
          "them more closely than one model, so its residuals are less representative of unseen scenes."),
    ("p", "Because the head mainly corrects brightness and color, a correction without a network was also tested: adding "
          "only the mean training residual <i>μ</i> of (3) to the ensemble. With the copy rule it gives 0.0445 over all patches "
          "and 0.0581 in group (c), against 0.0594 for the ensemble and 0.0509 for the head. A constant offset thus explains "
          "about 15% of the gain of the head, and the rest requires the network. An oracle that shifts every band of every "
          "patch by its true mean residual would reach 0.0350 in group (c). It uses the target and is not a method, but it "
          "shows that a large part of the remaining error is a radiometric shift that differs from patch to patch."),
    ("tab", "Table 5. Contribution of the components (RMSE; mean ± standard deviation over three runs where a head is trained)",
     [1500, 2788, 1300, 1600, 1600], [
        ["Base", "Head", "Copy rule", "All patches", "Target-absent patches"],
        ["One model", "none", "no", "0.0512", "0.0596"],
        ["Ensemble", "none", "no", "0.0489", "0.0574"],
        ["One model", "none", "yes", "0.0469", "0.0596"],
        ["Ensemble", "none", "yes", "0.0453", "0.0575"],
        ["Ensemble", "offset <i>μ</i> only, no network", "yes", "0.0445", "0.0565"],
        ["One model", "trained on one model", "no", "0.0489±0.0009", "0.0520±0.0007"],
        ["One model", "trained on one model", "yes", "0.0416±0.0007", "0.0527±0.0009"],
        ["Ensemble", "trained on one model", "no", "0.0467±0.0009", "0.0497±0.0006"],
        ["Ensemble", "trained on one model", "yes", "0.0398±0.0006", "0.0504±0.0008"],
        ["Ensemble", "trained on the ensemble", "yes", "0.0394±0.0007", "0.0499±0.0009"],
    ], {"size": 18, "align": ["left", "left", "center", "center", "center"]}),
    ("p", "Two further variants were tested on the first training run with the single-model base, whose RMSE is 0.0409 (the mean of the three runs is 0.0416). Removing the terrain covariates "
          "from the input changed the RMSE from 0.0409 to 0.0412, and averaging the head over the eight flips and "
          "transpositions of the patch left it at 0.0409. Neither difference exceeds the variation between runs. The "
          "terrain covariates remain in the reported model only because it was trained with them; they do not contribute "
          "to its accuracy."),
    ("h2", "4.5.  Qualitative results"),
    ("p", "Figure 3 shows four patches without a clear input. To avoid selecting favorable cases, the first three are the "
          "patches with the median gain in Europe, Africa and Asia East, and the fourth is a failure, the patch at the 5th "
          "percentile of the gain. The head mainly corrects brightness and color; both reconstructions remain smoother than "
          "the target, which agrees with the unchanged SSIM. In the failure case the head shifts the colors in the wrong "
          "direction and the RMSE rises from 0.023 to 0.037."),
    ("fig", "fig3_examples.png", 2520, 1898, "Figure 3. Examples without a clear input (true-color composites, one common "
            "stretch per row): three input dates, the UnCRtainTS ensemble, the proposed method and the target. Rows 1 to 3: "
            "the patch with the median gain in each region; row 4: a failure case"),
    ("h2", "4.6.  Comparison with other studies"),
    ("p", "On this protocol the published RMSE values are 0.051 for UnCRtainTS and for the earlier model introduced with "
          "the data set [[c:sen12mscrts]], and 0.049 for a variant of UnCRtainTS trained without uncertainty prediction, as "
          "reported in [[c:uncrtaints]]. "
          "The proposed method reaches 0.0398, and 0.0467 without the copy rule. Newer architectures, including diffusion "
          "models [[c:emrdm]] and change-aware models [[c:camtcr]], report further gains on this data set under their own "
          "training and evaluation settings, and their scores are not directly comparable with those obtained here. The "
          "present approach is complementary to them: the head and the copy rule need only the prediction of a base model "
          "and the inputs, so they can be attached to any such model, in the same spirit as methods that refine a reference "
          "reconstruction [[c:tcmcr]], [[c:decr]]. A second finding concerns "
          "evaluation rather than modeling. More than a fifth of the test patches of the standard protocol have their "
          "target among the inputs, and the choice of cloud detector decides which patches these are [[c:cmix]], "
          "[[c:tarrio]]. Scores that average over all patches mix cloud removal with the ability to recognize a clear "
          "input, and reporting the two separately, as in Table 3, makes results easier to interpret."),
    ("h2", "4.7.  Limitations"),
    ("p", "The study has several limitations. The copy rule depends on the protocol: it is effective because the target is "
          "selected with the same cloud detector, and about 40% of the total gain comes from it alone; on target-absent patches "
          "the gain of 12% over the strongest baseline is due to the head. The gain is uneven across sites, and two of 13 ROIs become "
          "worse. The validation split is small (three ROIs, of which one separates the methods), so the choice between "
          "variants rests on limited evidence; on that split the method improves on the strongest baseline by less than 1%. The head "
          "was trained on three regions and on a subset of the training split. The base model was itself trained on that "
          "split, so its predictions there are in-sample and its residuals differ from those on unseen scenes; out-of-fold "
          "predictions, the usual practice when one model is stacked on another, were not available. The offset <i>μ</i> "
          "and the scale <i>σ</i> were estimated on the single model and are applied to the ensemble unchanged. Structural similarity does not improve, "
          "which means that fine spatial detail under cloud is not recovered. The ensemble multiplies the inference cost of "
          "the base model by five. Finally, only one base model and one data set were examined."),

    ("h1", "5.", "CONCLUSION"),
    ("p", "This paper showed that a pretrained multitemporal cloud removal model can be improved after training, at low "
          "cost and without changing its weights. A residual correction head of 6.7 million parameters, a copy rule based on "
          "recomputed cloud masks and the mean of five released models lower the RMSE of UnCRtainTS on the official "
          "SEN12MS-CR-TS test protocol from 0.0512 to 0.0398±0.0006. Against the strongest baseline assembled from the same "
          "components the error is 12% lower, on all patches and on the patches whose target is not an input, and the "
          "confidence intervals obtained by resampling sites exclude zero. The copy rule and the head act on different "
          "patches: the first removes the error where a clear observation exists, the second reduces it by 14% where none "
          "exists. Terrain covariates and flip averaging did not help."),
    ("p", "The results also show that the standard protocol contains a large share of patches whose target is available "
          "among the inputs, so scores should be reported separately for these patches. Future work will train the head "
          "on all regions, test it on other base models and data sets, and address the "
          "recovery of spatial detail, for which a generative refinement of the corrected image is a natural candidate."),
]

DATA_AVAILABILITY = ("The SEN12MS-CR-TS data set analysed in this study is openly available from its authors [[c:sen12mscrts]]. "
                     "The code, the per-patch results of every method and the scripts that produce the tables and figures "
                     "are openly available at https://github.com/yankee-dail/soil-informed-diffusion.")

REFS = {
    "sentinel2": "M. Drusch <i>et al.</i>, “Sentinel-2: ESA's optical high-resolution mission for GMES operational services,” <i>Remote Sens. Environ.</i>, vol. 120, pp. 25–36, 2012, doi: 10.1016/j.rse.2011.11.026.",
    "weiss": "M. Weiss, F. Jacob, and G. Duveiller, “Remote sensing for agricultural applications: A meta-review,” <i>Remote Sens. Environ.</i>, vol. 236, p. 111402, 2020, doi: 10.1016/j.rse.2019.111402.",
    "king2013": "M. D. King, S. Platnick, W. P. Menzel, S. A. Ackerman, and P. A. Hubanks, “Spatial and temporal distribution of clouds observed by MODIS onboard the Terra and Aqua satellites,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 51, no. 7, pp. 3826–3852, 2013, doi: 10.1109/TGRS.2012.2227333.",
    "sen12mscrts": "P. Ebel, Y. Xu, M. Schmitt, and X. X. Zhu, “SEN12MS-CR-TS: A remote-sensing data set for multimodal multitemporal cloud removal,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 60, pp. 1–14, 2022, doi: 10.1109/TGRS.2022.3146246.",
    "shen2015": "H. Shen <i>et al.</i>, “Missing information reconstruction of remote sensing data: A technical review,” <i>IEEE Geosci. Remote Sens. Mag.</i>, vol. 3, no. 3, pp. 61–85, 2015, doi: 10.1109/MGRS.2015.2441912.",
    "sentinel1": "R. Torres <i>et al.</i>, “GMES Sentinel-1 mission,” <i>Remote Sens. Environ.</i>, vol. 120, pp. 9–24, 2012, doi: 10.1016/j.rse.2011.05.028.",
    "xiong": "Q. Xiong, G. Li, X. Yao, and X. Zhang, “SAR-to-optical image translation and cloud removal based on conditional generative adversarial networks: Literature survey, taxonomy, evaluation indicators, limits and future directions,” <i>Remote Sens.</i>, vol. 15, no. 4, p. 1137, 2023, doi: 10.3390/rs15041137.",
    "dsen2cr": "A. Meraner, P. Ebel, X. X. Zhu, and M. Schmitt, “Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion,” <i>ISPRS J. Photogramm. Remote Sens.</i>, vol. 166, pp. 333–346, 2020, doi: 10.1016/j.isprsjprs.2020.05.013.",
    "ebel2021": "P. Ebel, A. Meraner, M. Schmitt, and X. X. Zhu, “Multisensor data fusion for cloud removal in global and all-season Sentinel-2 imagery,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 59, no. 7, pp. 5866–5878, 2021, doi: 10.1109/TGRS.2020.3024744.",
    "gao2020": "J. Gao, Q. Yuan, J. Li, H. Zhang, and X. Su, “Cloud removal with fusion of high resolution optical and SAR images using generative adversarial networks,” <i>Remote Sens.</i>, vol. 12, no. 1, p. 191, 2020, doi: 10.3390/rs12010191.",
    "darbagh": "F. N. Darbaghshahi, M. R. Mohammadi, and M. Soryani, “Cloud removal in remote sensing images using generative adversarial networks and SAR-to-optical image translation,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 60, pp. 1–9, 2022, doi: 10.1109/TGRS.2021.3131035.",
    "hs2p": "Y. Li, F. Wei, Y. Zhang, W. Chen, and J. Ma, “HS2P: Hierarchical spectral and structure-preserving fusion network for multimodal remote sensing image cloud and shadow removal,” <i>Inf. Fusion</i>, vol. 94, pp. 215–228, 2023, doi: 10.1016/j.inffus.2023.02.002.",
    "formercr": "S. Han, J. Wang, and S. Zhang, “Former-CR: A transformer-based thick cloud removal method with optical and SAR imagery,” <i>Remote Sens.</i>, vol. 15, no. 5, p. 1196, 2023, doi: 10.3390/rs15051196.",
    "wang2023": "Y. Wang, B. Zhang, W. Zhang, D. Hong, B. Zhao, and Z. Li, “Cloud removal with SAR-optical data fusion using a unified spatial–spectral residual network,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 62, pp. 1–20, 2024, doi: 10.1109/TGRS.2023.3339210.",
    "gao2021": "J. Gao, Y. Yi, T. Wei, and G. Zhang, “Sentinel-2 cloud removal considering ground changes by fusing multitemporal SAR and optical images,” <i>Remote Sens.</i>, vol. 13, no. 19, p. 3998, 2021, doi: 10.3390/rs13193998.",
    "utilise": "C. Stucker, V. S. F. Garnot, and K. Schindler, “U-TILISE: A sequence-to-sequence model for cloud removal in optical satellite time series,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 61, pp. 1–16, 2023, doi: 10.1109/TGRS.2023.3333391.",
    "useqnet": "Q. Zhang <i>et al.</i>, “U-SeqNet: Learning spatiotemporal mapping relationships for multimodal multitemporal cloud removal,” <i>GIScience Remote Sens.</i>, vol. 61, no. 1, p. 2330185, 2024, doi: 10.1080/15481603.2024.2330185.",
    "xu2025": "C. Xu, Z. Wang, L. Chen, and X. Meng, “Spatiotemporal interactive learning for cloud removal based on multi-temporal SAR–optical images,” <i>Remote Sens.</i>, vol. 17, no. 13, p. 2169, 2025, doi: 10.3390/rs17132169.",
    "uncrtaints": "P. Ebel, V. S. F. Garnot, M. Schmitt, J. D. Wegner, and X. X. Zhu, “UnCRtainTS: Uncertainty quantification for cloud removal in optical satellite time series,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)</i>, 2023, pp. 2086–2096, doi: 10.1109/CVPRW59228.2023.00202.",
    "camtcr": "G. You, F. Xu, J. Pan, R. Dong, W. Yang, and G.-S. Xia, “Change-aware multi-temporal cloud removal,” <i>Sci. China Inf. Sci.</i>, vol. 69, no. 3, p. 132306, 2026, doi: 10.1007/s11432-025-4669-x.",
    "tcmcr": "X. Shi, J. Zheng, L. Liu, L. Zhou, and X. Bao, “TCM-CR: Multi-temporal SAR–optical cloud removal with a reference image and gated bounded residual,” <i>Remote Sens.</i>, vol. 18, no. 15, p. 2443, 2026, doi: 10.3390/rs18152443.",
    "cosmdiff": "Y. Yuan, J. Zhou, L. Lin, Y. Yu, and Q. Liu, “CosmDiff: Integrating multitemporal optical-SAR data with conditional diffusion models for optical satellite time series reconstruction,” <i>IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.</i>, vol. 19, pp. 5722–5740, 2026, doi: 10.1109/JSTARS.2026.3655691.",
    "baluk": "S. I. Baluk and V. Ya. Antoniv, “Satellite data reconstruction under cloud cover for corn yield forecasting via multimodal fusion,” <i>Sci. Bull. UNFU</i>, vol. 36, no. 3, pp. 79–85, 2026, doi: 10.36930/40360308.",
    "seqdiff": "X. Zhao and K. Jia, “Cloud removal in remote sensing using sequential-based diffusion models,” <i>Remote Sens.</i>, vol. 15, no. 11, p. 2861, 2023, doi: 10.3390/rs15112861.",
    "ddpmcr": "R. Jing, F. Duan, F. Lu, M. Zhang, and W. Zhao, “Denoising diffusion probabilistic feature-based network for cloud removal in Sentinel-2 imagery,” <i>Remote Sens.</i>, vol. 15, no. 9, p. 2217, 2023, doi: 10.3390/rs15092217.",
    "diffcr": "X. Zou <i>et al.</i>, “DiffCR: A fast conditional diffusion framework for cloud removal from optical satellite images,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 62, pp. 1–14, 2024, doi: 10.1109/TGRS.2024.3365806.",
    "idfcr": "M. Wang, Y. Song, P. Wei, X. Xian, Y. Shi, and L. Lin, “IDF-CR: Iterative diffusion process for divide-and-conquer cloud removal in remote-sensing images,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 62, pp. 1–14, 2024, doi: 10.1109/TGRS.2024.3378720.",
    "decr": "J. Sui, Y. Ma, W. Yang, X. Zhang, M.-O. Pun, and J. Liu, “Diffusion enhancement for cloud removal in ultra-resolution remote sensing imagery,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 62, pp. 1–14, 2024, doi: 10.1109/TGRS.2024.3411671.",
    "emrdm": "Y. Liu, W. Li, J. Guan, S. Zhou, and Y. Zhang, “Effective cloud removal for remote sensing images by an improved mean-reverting denoising model with elucidated design space,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2025, pp. 17851–17861, doi: 10.1109/CVPR52734.2025.01663.",
    "chen2025": "J. Chen, X. Tong, Y. Sun, and Z. Xiao, “Cloud removal method for remote sensing images based on SAR-guided conditional diffusion model and style adaptation,” <i>IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.</i>, vol. 18, pp. 22770–22783, 2025, doi: 10.1109/JSTARS.2025.3599162.",
    "hu2025": "Y. Hu, S. Lohit, U. S. Kamilov, and T. K. Marks, “Multimodal diffusion bridge with attention-based SAR fusion for satellite image cloud removal,” <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 63, pp. 1–12, 2025, doi: 10.1109/TGRS.2025.3604654.",
    "dmdiff": "W. Zhang, J. Mei, and Y. Wang, “DMDiff: A dual-branch multimodal conditional guided diffusion model for cloud removal through SAR-optical data fusion,” <i>Remote Sens.</i>, vol. 17, no. 6, p. 965, 2025, doi: 10.3390/rs17060965.",
    "cmix": "S. Skakun <i>et al.</i>, “Cloud Mask Intercomparison eXercise (CMIX): An evaluation of cloud masking algorithms for Landsat 8 and Sentinel-2,” <i>Remote Sens. Environ.</i>, vol. 274, p. 112990, 2022, doi: 10.1016/j.rse.2022.112990.",
    "tarrio": "K. Tarrio <i>et al.</i>, “Comparison of cloud detection algorithms for Sentinel-2 imagery,” <i>Sci. Remote Sens.</i>, vol. 2, p. 100010, 2020, doi: 10.1016/j.srs.2020.100010.",
    "baetens": "L. Baetens, C. Desjardins, and O. Hagolle, “Validation of Copernicus Sentinel-2 cloud masks obtained from MAJA, Sen2Cor, and FMask processors using reference cloud masks generated with a supervised active learning procedure,” <i>Remote Sens.</i>, vol. 11, no. 4, p. 433, 2019, doi: 10.3390/rs11040433.",
    "fmask4": "S. Qiu, Z. Zhu, and B. He, “Fmask 4.0: Improved cloud and cloud shadow detection in Landsats 4–8 and Sentinel-2 imagery,” <i>Remote Sens. Environ.</i>, vol. 231, p. 111205, 2019, doi: 10.1016/j.rse.2019.05.024.",
    "cloudsen12": "C. Aybar <i>et al.</i>, “CloudSEN12, a global dataset for semantic understanding of cloud and cloud shadow in Sentinel-2,” <i>Sci. Data</i>, vol. 9, no. 1, p. 782, 2022, doi: 10.1038/s41597-022-01878-2.",
    "kappamask": "M. Domnich <i>et al.</i>, “KappaMask: AI-based cloudmask processor for Sentinel-2,” <i>Remote Sens.</i>, vol. 13, no. 20, p. 4100, 2021, doi: 10.3390/rs13204100.",
    "ganaie": "M. A. Ganaie, M. Hu, A. K. Malik, M. Tanveer, and P. N. Suganthan, “Ensemble deep learning: A review,” <i>Eng. Appl. Artif. Intell.</i>, vol. 115, p. 105151, 2022, doi: 10.1016/j.engappai.2022.105151.",
    "srtm": "T. G. Farr <i>et al.</i>, “The Shuttle Radar Topography Mission,” <i>Rev. Geophys.</i>, vol. 45, no. 2, p. RG2004, 2007, doi: 10.1029/2005RG000183.",
    "unet": "O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in <i>Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015</i>, Cham, Switzerland: Springer, 2015, pp. 234–241, doi: 10.1007/978-3-319-24574-4_28.",
    "senet": "J. Hu, L. Shen, S. Albanie, G. Sun, and E. Wu, “Squeeze-and-excitation networks,” <i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 42, no. 8, pp. 2011–2023, 2020, doi: 10.1109/TPAMI.2019.2913372.",
    "ssim": "Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image quality assessment: From error visibility to structural similarity,” <i>IEEE Trans. Image Process.</i>, vol. 13, no. 4, pp. 600–612, 2004, doi: 10.1109/TIP.2003.819861.",
    "sam": "F. A. Kruse <i>et al.</i>, “The spectral image processing system (SIPS)—interactive visualization and analysis of imaging spectrometer data,” <i>Remote Sens. Environ.</i>, vol. 44, no. 2–3, pp. 145–163, 1993, doi: 10.1016/0034-4257(93)90013-N.",
    "efron": "B. Efron, “Bootstrap methods: Another look at the jackknife,” <i>Ann. Statist.</i>, vol. 7, no. 1, pp. 1–26, 1979, doi: 10.1214/aos/1176344552.",
    "wilcoxon": "F. Wilcoxon, “Individual comparisons by ranking methods,” <i>Biometrics Bull.</i>, vol. 1, no. 6, pp. 80–83, 1945, doi: 10.2307/3001968.",
}
