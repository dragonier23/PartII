## Assignment 3: Unsupervised PoS Tagging

### Q1. Can I use the same data for training and testing in the unsupervised experiments?

Yes.

For the main unsupervised experiments, you should assume that the training and test data are the same. This is possible because the unsupervised methods do not use the gold PoS labels during training. 

However, you should think about how you split the data if you investigate other settings.

### Q2. What if I want to include a supervised model as an additional comparison?

You may do so.

You should also consider and discuss whether the resulting comparison with the unsupervised models is fair.

### Q3. How much of the report should describe the algorithms?

Keep standard algorithm descriptions relatively brief.

You do not need to reproduce large amounts of material already covered in the lectures or handout.

Important implementation details should generally be documented through appropriate comments in the code. The report should focus primarily on your results and analysis.

### Q4. What should the report focus on?

The report should focus on:

* presenting your experimental results clearly;
* comparing different models and experimental settings;
* explaining and interpreting the results; and
* providing additional insightful analysis where appropriate.

### Q5. How should I present the results?

Please present the results clearly and professionally, using tables or figures where appropriate.

You should include the required results for all models and report results for both the **coarse-grained** and **fine-grained** tag sets.

### Q6. How many epochs should I train for?

For the relevant trainable models, please train for **at least 30 epochs**. Regardless of how many epochs you train for in total, you must **record and report the results obtained exactly at the end of epoch 30**.

The epoch-30 results serve as a fixed checkpoint that allows us to compare results consistently across submissions. You are welcome to continue training beyond 30 epochs and to report and analyse results from additional checkpoints.

Training may take considerable time on a local PC, so please start your experiments sufficiently early and do not leave model training until immediately before the deadline.


### Q7. What should I put in the README?

The README should primarily explain **how to run your submission**.

It should include:

* the environment in which the code was implemented and tested;
* a brief overview of the code structure;
* how to run the required experiments; and
* how to reproduce the results reported in the report.

The README does **not** need to provide a detailed explanation of the algorithms.

Its main purpose is to allow one to understand how the code is organised and successfully execute/reproduce it.

### Q8. Do I need to provide an environment specification?

Yes.

Please provide sufficient information to recreate the environment required by your code.

This might, for example, take the form of a requirements file or another appropriate environment specification.

### Q9. Do I need an execution script?

Yes.

Your submission should include a script that can run the required experiments and reproduce the results reported in your report.

The experiments described in your report should correspond to experiments that can actually be run from the submitted code.

### Q10. Will our submission actually be executed?

A proportion of submissions will be randomly selected for execution.

You should therefore test your submitted code and instructions carefully.

If the reported results cannot be reproduced from the submitted code, this may be referred to the examiners.

### Q11. What aspects of the code are assessed?

The main emphasis is on the **correct and complete implementation of the required models**.

For the overall code component, approximately:

* **90%** concerns the implementation/completeness of the required models; and
* **10%** concerns the README and the overall usability/readability of the submission.

Your code should therefore be correct, complete and reasonably easy to understand and run.

### Q12. What aspects of the report are assessed?

The report assessment focuses on three broad areas:

* **report structure and clarity**;
* **presentation of results**; and
* **analysis and discussion**.

A strong report should make the experiments easy to understand, clearly present the required results, and provide meaningful comparative analysis rather than simply repeating numerical scores.

### Q13. Can I use the sample report as a template?

It can be used as a **writing and presentation reference**, for example for organisation, clarity and level of detail.

However, the assignment specification of that report is not identical to the current one, and the sample report is not a model solution.

Do not assume that its algorithms, implementation details or experimental settings are necessarily appropriate for this year's assignment.

Also, you should use ACL template as instructed in the assignment3.pdf

### Q14. Can I conduct my own additional exploration?

Yes.

We encourage students to carry out their own meaningful exploration beyond the minimum required experiments.

This might involve additional experimental settings, diagnostic analyses or comparisons that help you understand the behaviour of the models.

However, additional exploration does not replace the required models, required experiments or required reported results.
