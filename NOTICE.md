# Software and data scope

The project source implements the search, repair programs, learner, probes, evaluation and verification tools. The original Python package name is `aprpt`. The training system uses LeRobot, PyTorch, PEFT, MuJoCo, robosuite, hf-libero and related dependencies. The [training guide](docs/TRAINING.md) lists the separate LIBERO and LIBERO-PRO resources, base policy, tokenizer and demonstrations required for fresh simulations. Obtain them from their providers under the applicable terms.

The ConSFT weighting implementation follows Zhang et al., *Preserving Foundational Capabilities in Flow-Matching VLAs through Conservative SFT*, and the schedule in the authors' [reference implementation](https://github.com/tyzhang2907/ConservativeSFT). Adapter interpolation implements the RETAIN strategy of Yadav et al., *Robust Finetuning of Vision-Language-Action Robot Policies via Parameter Merging*. The respective source comments describe the settings used here.

The archived exchanges are experimental records. They preserve the model's final messages, including rationales supplied in its JSON output. Operational logs, authentication data and external training assets are excluded. The public code license applies to the contributors' software. It does not grant rights to third-party assets, services, model outputs or separate research records.
