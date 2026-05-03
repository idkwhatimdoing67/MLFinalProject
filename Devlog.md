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

baseline_models.py
Starting on logistic regression, I'm creating the sigmoid method right now.
I'll be referencing literature I take derive my implementation from as I go, ISLR was great to refresh the sigmoid logic
McKinney's Python for Data Analysis is good for best practice implementation details like np vectorization.

Continuing on with logreg fit method:
I utilized Bishop's ML book to derive the logic for the gradient descent.
We initialize the line as y=mx+b and apply the sigmoid to it
Grad descent logic had us calculate derviatives of weights and bias (I applied this to the mean rather than total).
We decrement the weights based off of this.

Final two methods for logreg return the predicted probability and corresponding classification


deep_learning_models.py:
This will be the bulk of the advanced logic.  This file will encapsulate the deep-learning classes
First create a layer class to act as middleman between the NN class and the specific math classes, this will effectively allow us to mix and match different components.  An example being using dense -> ReLU -> dense -> sigmoid, feeding these layers will allow an implementation however mixing and matching can create new ones.
    Rather than hardcoding a single model this will allow the possibility of testing varied models.

Created Dense Class:
Worked through writing in the forward/backward methods that will actual drive the model.
Borrowed logic again from Bishop's ML book to help write this.

Created both Sigmoid and ReLU classes,
ReLU was quite easy for logic thankfully with either X or 0
Sigmoid was simpler after working on it in the logistic code.

Wrote final NN driver class
Includes method to add layers
Predict method to send data through the layers
Fit method to evaluate model and error


Now that we have code needed for MLP I want to start on the ResNet and RNN logic.  Goal will be to build these out first before trying to piece everything together.  I'd rather have these pieces built to completion first.

ResisualBlock Layer code written for ResNet
Define two dense layers and a ReLU layer
Wrote in forward method to send data through NN to learn the adjustment before adding original input
Back method backpropagates the error and allows adjustments of the NN, sent back by adding error to dense layers to prevent vanishing problem.  Reference Bishop's ML book for that detail.

Starting on RNN class:
When writing new randn lines realized I set a randint earlier in Dense class, corrected that.

Wrote in the forward class for RNN, leaned on Bishop's book for the math logic for forward
Effectively looped through 6 months of data, using the RNN equation to apply Tanh activation to the sum of the old month data and new month data.

Backpropagation is being written also inspired by Bishop's book, implementation involves adding back the derivatives over time rather than re-calculation over each month.  According to him this is the more computationally sound method.
Overall this method is responsible for determining the sum of each feature's decision making over 6 months before making gradient adjustments off of that sum and sending the model through another forward pass.


EDA.py
Originally written for google colab, I've included the file here as a standalone.  I'll note in the official README that this doesn't have to be run though can be.  It's designed to just spit out some diagnostics on the dataset in preparation for pre-processing.

The workflow was derived from Geron's "Hands-on Machine Learning" book along with ISLR as inspiration for the heatmap correlation matrix.


preprocessor.py
Begin writing the formal preprocessing script.  Will be taking more inspiration from Geron's book for the chapter on end-to-end workflows in ML.  The goal of this code will be to take the conclusions made from the EDA.py and make adjustments to the dataset accordingly.

The methods have been written in, I borrowed more inspiration from Geron's book when it came to the workflow as well as a two method approach for preventing data-leakage as well as discussing the practical differences for scaling that came into effect when determining how to best scale the varying data I had.

main.py
Putting everything together, as the classes were designed to provide the building blocks for the neural network models main is designed to be the glue that puts them together in a way.

Helpful for conceptually understanding as I'm putting each layer together and directly defining the output and input as it flows through.  Just need to write a helper method to check accuracy.

Made adjustments, added logistic regression (the entire point of writing it was to compare and I almost forgot it in main).
Added an evaluation helper function for comparison.

Initial Testing / Bugs:
Testing initial runs for main, bugfix in Sigmoid code forgot a - sign
New error:
Made the mistake of forgetting that my cols for the dataset weren't named.
I wrote the preprocessor code after the EDA which was a stand-alone script.  While I converted col names there I mistakenly forgot to rename them in preprocessing and caused that error.
    Need to adjust preprocessor or dataloader for that.
    Dataloader adjusted for col standardization.
New bug fix in preprocessor, initialized an area with incorrect parenthesis/bracket amount
Another bug in data_loader, fixed the train/test split, accidentally flipped some vars around in the initialization
Bug in main "can't interpret 16 as datatype"
    Looks like I can fix by wrapping another set of parenthesis in RNN init and Dense init for the Bias var
    Needs to be interpreted as a tuple
New bug for evaluation section in main
    Yeah that's on me
    In my haste I seemed to forget about training the models and went straight to eval
    Going to fix that and hope this all works
One more bug, wrote in range "shape" instead of range "epochs" in my NN code, caused error there
Added return statement to sigmoid layer in NN code. Did good work in allowing a lot of main to run; new issue though.
    New note, np.zeros not np.zeroes
Fixed RNN.forward to adjust initialization of self.hidden_states to be 3D
    Adjust reverse((time_steps)) to be reverse(range(time_steps))
    RNN.backward looks fixed

First proper test done.  Will begin working with experiment log now.

Notes:
Interesting that NN's predicted basically every single person to default resulting in 22.12% accuracy
About 22% of the clients in the data defaulted.
What's interesting to note is that I initially used an MSE metric for model fitting when literature suggests BCE is superior.
I'm going to see if I can code that into my fit method and find different results.

NN Update:
I've semi-successfully implemented BCE.  While there are some strange outputs for the log-loss tracking the accuracies of the MLP and Resnet models shot up.  Still slightly under LogReg though.

I want to continue working on the implementation to hopefully get some clean log entries
After a closer look I got 77.8% accuracy on a couple of the NNs off initial testing.
    Turns out that's the amount of people in the dataset who didn't default.  It just guess nobody would default.

BCE won't be implemented.  I've run into too many issues with trying to convert the classes over to using it in terms of gradient overflow without any actual model improvements.  The final report will use MSE as the error measure for the models I'm evaluating.

Experiments:
Trial 2 was done with higher epochs and lower LR
MLP defaulted to assuming everyone would default
ResNet said nobody would
RNN was much lower than LogReg but at least began to make independent decisions

Trial 3:
MLP did much better, ResNet also saw improvement.
RNN is left in the dust for the 3
None of them beat Log_Reg base

Trial 4:
Interesting results, I lowered LR and Epochs to see change
MLP performed worse with lower Epochs
RNN performed better
ResNet performed better

Trial 5:
Lowered LR kept epochs at 1000
MLP saw massive boost
Resnet lost accuracy
RNN saw boost as well

Trial 6:
LR Kept the same
Epochs went up to 3000

MLP went from 73% to 47%
Resnet stayed consistent around 52%
RNN took lead at 59%


Due to the LR being so small individual error isn't moving I'll bump it back up and focus on large Epochs

Trial 7:
Epochs went to 6000
LR bumped up slightly

MLP stayed around 68, Resnet dropped to 26, RNN at 49.87

Final trial will shrink Epochs slightly and keep LR


Trial 8:
Epochs 5000
LR same
Ultimately we see MLP as the winner of NN models for this dataset, ResNet and RNN stay around 50%.
ResNet is the most sensitive to Epoch amount while RNN and MLP kept consistent.


