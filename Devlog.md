The file will act as the development log for the code surrounding this experiment.
I've gone in so far and done some analysis on the data as well as attempted to frame my workflow/process into a flowchart and UML diagram.  While these diagrams might not be strictly descriptive of the final product I hope that I can treat them as a general skeleton for what I will build.

The flow chart:
1. Import data from UCIMLRepo to code
2. Train/Test Split (20%), we'll experiment on 80% and leave the 20% alone for the end.
3. Conduct Exploratory Data Analysis, understand what I'm working with, initial observations
4. Preprocessing work based off the EDA results.
5. Build baseline models to develop a benchmark.
    Logistic Regression and Decision Tree come to mind
6. Evaluation of these models
7. Build the deep learning model
    Depending on time:
    MLP
    RNN
    ResNet
8. Final Evaluation on these deep-learning models.  Did they work better than baseline?  Which worked best with test data?

Split off into classes:
Dataloader will feed into Preprocessor.  These both will take care of initial dataloading/preprocessing work.
LogRegression will act as a class of my implemented logistic regression

The Neural Network class structure will be a bit more complicated and so will be built in multiple classes:
Neural Network
    Will act as the "driver" class where it will interact as the point of contact for the rest of the code
    Will call deeper classes for varying models: MLP, RNN, ResNet
The specifics I'll have to draw up.  First I want to focus on the foundational pieces like preprocessing and getting logregression working.


data_loader.py:
My work on this is done, a simply class implementation I want to do my best to cite best practices from recommended texts
While I noted a train/test split in my original plan, I haven't specified a stratified split before.  Apparently this is a good practice according to Geron (2019) as I noted in my code comments.  Will properly cite all these books used in my report paper.

