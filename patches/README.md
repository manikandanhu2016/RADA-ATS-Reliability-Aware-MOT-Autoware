# Patches

`eval_build_vs_paper_build.patch` shows every change between the tracker build that produced the paper's campus results (RADA-ATS as published) and the evaluation build in `../autoware_multi_object_tracker`. The changes make the RADA weights and the ATS rule parameters, and add the measurement gate, direct-input mode and per-frame logging. With the default parameters, both builds give identical output.

For the full change set against upstream Autoware Universe `2512383a`, run `bash tools/make_upstream_diff.sh`.
