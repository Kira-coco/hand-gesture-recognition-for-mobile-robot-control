# Submission packaging

The Windows launchers and Python runtime configuration use paths relative to the
extracted project. The comparison and dataset analysis renderers emit English
reports. The five trained SVM files, pretrained hand landmark model, experiment
photos, split manifests and saved prediction records come from the verified
portable project copy. Benchmark values are the recorded experimental values.

Models use pinned scikit-learn and related dependencies. Open the archive only
as a single extracted project so that the model, split and image paths resolve
together. Models and results can be regenerated in a separate copy using the
documented commands.
