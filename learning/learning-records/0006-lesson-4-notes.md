# Lesson 4: notes mostly right, explain-back answer still pending
Right: 17 keypoints, boxes vs CLIP, YOLO11m-pose fine-tuned on Harmony4D and VICOS on Kaggle, 70% to 79%, RTMO better on jiu-jitsu.
To revisit: 79% (both people found, public images; measured) vs 0.79 (detector ROC-AUC; fine-tune's effect not measured);
the comparison for 79% is the starting model (70%), RTMO scored 80%; RTMO is unrelated to why the detector uses boxes.
Asked: what RTMO is and why it was not fine-tuned (docs/KAGGLE_FINETUNE.md, "Why YOLO11-pose and not MMPose").
Explain-back given: YOLO11m-pose; both-people detection improved from 70% (said "90%" as the end value, correct is 79%);
effect on results unknown. Lesson 4 done. Asked whether the pose model matters and whether elbows/wrists are used.
Warm-up for lesson 5: 79% vs 0.79; which keypoints the pipeline uses.
