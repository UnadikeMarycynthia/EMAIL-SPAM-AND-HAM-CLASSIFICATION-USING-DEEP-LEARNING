# EMAIL-SPAM-AND-HAM-CLASSIFICATION-USING-DEEP-LEARNING
# PROJECT DOCUMENTATION


## 1. Introduction

This project focuses on building a machine learning model that can classify email messages as either spam or ham. Spam refers to unwanted or junk messages, while ham refers to genuine emails that are not spam.

The main aim of this project is to train a model that can identify the difference between spam and genuine emails by learning from the words and patterns found in the messages.

The project uses a deep learning approach, specifically a neural network containing an Embedding layer and an LSTM layer. The work follows different stages, including importing libraries, loading and exploring the dataset, balancing the data, cleaning the text, visualising words, converting text into numerical sequences, building the model, training it and evaluating its performance.

## 2. Libraries and Tools Used

The following Python libraries and tools were used throughout the project:

**Pandas:** Used to load the dataset, organise information and work with rows and columns.

**NumPy:** Used for numerical operations and handling numerical data.

**Matplotlib:** Used to create graphs and visualisations.

**Seaborn:** Used to create statistical charts, including the count plot for comparing spam and ham messages.

**String:** Used to access punctuation characters that were removed during text cleaning.

**NLTK:** Used for natural language processing, especially for accessing English stopwords.

**WordCloud:** Used to create word clouds that show frequently used words in spam and ham emails.

**TensorFlow and Keras:** Used to build, compile and train the deep learning model.

**Scikit-learn:** Used to split the dataset into training and testing data.

## 3. Importing and Understanding the Dataset

The first stage of the project involved importing the necessary Python libraries and preparing the environment for the work.

The dataset was uploaded into Google Colab using the file upload function. After uploading the dataset, Pandas was used to read the CSV file into a DataFrame called `df`.
<img width="1485" height="847" alt="image" src="https://github.com/user-attachments/assets/6c3de8ab-eb79-4a06-bf18-6f36a08ec3ff" />


The `df.head()` function was used to display the first five rows of the dataset. This helped me understand how the information was arranged and what type of data was available.

The dataset contains different columns, including:

- Unnamed: 0 – Contains the original index values.
- label – Identifies whether an email is spam or ham.
- text – Contains the actual email messages.
- label_num – Contains the numerical representation of the email labels.

The label column contains the two main categories: spam and ham. These labels are important because they are what the model will learn to predict.

## 4. Exploring the Dataset and Class Distribution

After loading the dataset, the next step was to understand how the spam and ham messages were distributed.

A count plot was created using Seaborn to compare the number of spam emails with the number of ham emails.

From the visualisation, I observed that the dataset contained more ham messages than spam messages. This means that the dataset was imbalanced because one category had more examples than the other.

An imbalanced dataset can affect how a machine learning model learns. For example, the model might become more familiar with ham messages because they appear more frequently, making it difficult for the model to recognise spam messages correctly.

Understanding the distribution of the dataset helped me identify the need to balance the two categories before training the model.

## 5. Balancing the Dataset Through Downsampling

To solve the class imbalance problem, I used a technique called downsampling.

Downsampling involves reducing the number of examples in the majority class so that it has approximately the same number of records as the minority class.

In this project, I separated the ham messages from the spam messages. I then randomly selected the same number of ham messages as the number of spam messages using the `sample()` function.

The `random_state=42` setting was used to make sure that the random selection could be reproduced.

After selecting the records, both groups were combined into a new DataFrame called `balanced_data`.

Another count plot was created to check whether the two categories were now balanced.

This step was important because it helped give the model an equal opportunity to learn from both spam and ham messages instead of favouring one category.

However, downsampling also means that some ham messages are removed from the original dataset, which may result in losing some useful information.

## 6. Cleaning the Email Text

Data cleaning is an important part of preparing text data for machine learning. Email messages can contain punctuation, unnecessary words and other information that may not be useful for classification.

In this project, I performed different text-cleaning operations to prepare the email messages.

First, I removed the word "Subject" from the email text because it was not necessary for the text analysis.

Next, I created a function to remove punctuation marks using Python's `string.punctuation`. This helped remove symbols such as commas, full stops and other punctuation characters.

After removing punctuation, I created another function to remove stopwords using the NLTK library.

Stopwords are common words such as "the", "is", "a" and "and". These words appear frequently in normal sentences but may not provide much useful information for identifying spam messages.

The text was also converted into lowercase so that words written with different capitalisation would be treated consistently.

After these operations, the remaining words were joined together to form cleaned email messages.

These cleaning steps helped reduce unnecessary information and prepare the text for the next stage of the project.

Stemming and lemmatisation were also discussed as common text-preprocessing techniques, although they were not applied in the cleaning functions used in this notebook.

## 7. Visualising Words Using Word Clouds

After cleaning the email messages, I used WordCloud to visualise the words found in the spam and ham categories.

A word cloud is a visual representation of text where frequently occurring words appear larger than less frequently occurring words.

I created separate word clouds for spam emails and ham emails. This made it easier to compare the words commonly used in both categories.

The word clouds helped me understand the differences between the two types of email messages and identify words that appeared frequently in spam messages.

This visualisation was useful because it provided a simple way to explore the text data before building the machine learning model.

## 8. Splitting the Dataset into Training and Testing Data

Before training the model, the balanced dataset was divided into two separate portions using the `train_test_split()` function from Scikit-learn.

The dataset was divided using an 80/20 split.

The training data contained 80% of the records, while the testing data contained the remaining 20%.

The training data was used to teach the model how to recognise patterns in spam and ham messages.

The testing data was used to check how well the model performed on messages it had not used for training.

The `random_state=42` parameter was included to make the splitting process reproducible.

## 9. Tokenisation and Padding

Since a deep learning model cannot directly understand ordinary words, the email messages needed to be converted into numerical values.

This process was carried out using tokenisation.

Tokenisation involves assigning numerical values to individual words so that the model can process the text.

In this project, I used the Keras Tokenizer to create a vocabulary from the training email messages. Each word was assigned an integer based on the vocabulary.

The messages were then converted into sequences of numbers using `texts_to_sequences()`.

After tokenisation, padding was applied using `pad_sequences()`.

Padding makes sure that all email sequences have the same length. In this project, the maximum sequence length was set to 100.

Shorter messages were padded with additional values, while longer messages were truncated to fit the selected length.

The labels were also converted into binary numerical values, where spam was represented as 1 and ham was represented as 0.

This preparation allowed the email messages and their labels to be used as inputs and targets for the deep learning model.

## 10. Building the Deep Learning Model

After preparing the dataset, the next stage was to create the deep learning model.

I used the Sequential model from Keras to build the neural network. The model contains different layers that work together to learn patterns from the email messages.

The first layer was the Input layer, which specified that the model would receive sequences with a length of 100.

The second layer was the Embedding layer. This layer converts the numerical representation of each word into a dense vector of 32 dimensions. It helps the model learn meaningful relationships between words.

The third layer was the LSTM layer, which contains 16 units. LSTM stands for Long Short-Term Memory. It is useful for processing sequences because it can learn information from the order of words in a message.

The fourth layer was a Dense layer containing 32 units with ReLU activation. This layer helps the model learn additional patterns from the information processed by the previous layer.

Finally, the output layer contained one unit with sigmoid activation. The sigmoid function produces a value between 0 and 1, which is suitable for this binary classification task.

The model was compiled using the Adam optimiser, Binary Crossentropy as the loss function and accuracy as the evaluation metric.

The Input layer also helps Keras understand the shape of the incoming data and build the model correctly before displaying its summary.

## 11. Training the Model and Using Callbacks

After building and compiling the model, I trained it using the `model.fit()` function.

The model was trained for up to 20 epochs with a batch size of 32.

An epoch means one complete pass through the training dataset. During training, the model makes predictions, compares them with the correct answers, calculates the errors and adjusts its internal weights to improve its predictions.

Two important callbacks were used during training: EarlyStopping and ReduceLROnPlateau.

**EarlyStopping**

EarlyStopping helps prevent unnecessary training when the model stops improving.

In this project, it monitored validation accuracy. If the validation accuracy did not improve for a specified number of consecutive epochs, training was stopped automatically.

The setting `restore_best_weights=True` was also used. This allows the model to restore the weights from the epoch where the best monitored result was achieved.

This is useful because continuing to train a model without improvement can waste time and may increase the risk of overfitting.

**ReduceLROnPlateau**

ReduceLROnPlateau helps the model adjust its learning rate when improvement becomes slow.

The learning rate controls how much the model changes its weights during training.

When the validation loss stops improving for two epochs, the learning rate is reduced by multiplying it by 0.5.

Reducing the learning rate allows the model to make smaller and more careful adjustments instead of making large changes that could prevent it from improving.

The notebook first tested EarlyStopping with a patience value of 3. Training stopped after epoch 5 because validation accuracy had not improved for three consecutive epochs after its best result at epoch 2.

The model was then trained again using a patience value of 10.

These callbacks helped manage the training process and improve the way the model learned from the dataset.

## 12. Evaluating the Model

After training the model, I used the `model.evaluate()` function to check how well it performed on the testing data.

The evaluation process calculated the model's loss and accuracy.

The notebook recorded the following results:

- Training accuracy: Approximately 97.21%.
- Testing accuracy: Approximately 95.33%.

The testing accuracy of 95.33% means that the model correctly classified approximately 95.33% of the test examples.

The difference between training and testing accuracy was relatively small, which suggests that the model learned useful patterns and performed well on the testing data.

However, accuracy alone does not explain every type of classification error. Other evaluation techniques, such as a confusion matrix, precision, recall and F1-score, could provide more information about how well the model identifies spam and ham messages.

## 13. Visualising Training and Validation Accuracy

The final stage involved creating a graph to compare the training accuracy and validation accuracy across different epochs.

The graph was created using Matplotlib.

Training accuracy shows how well the model performs on the data used to train it, while validation accuracy shows how well it performs on the data used to monitor its learning progress.

The graph helps identify whether the model is improving as training continues.

If training accuracy keeps increasing while validation accuracy stops improving or begins to decrease, it may be a sign of overfitting.

This visualisation makes it easier to understand the model's learning behaviour and evaluate its performance during training.

## 14. Challenges and Observations

During this project, one of the important things I observed was that raw text data cannot be directly used by a deep learning model. It must first be cleaned and converted into numerical sequences.

Another challenge was understanding the class imbalance in the dataset. Since there were more ham messages than spam messages, I needed to apply downsampling to make the two categories more balanced.

I also learned the importance of tokenisation and padding because the model requires numerical inputs with consistent sequence lengths.

Understanding the different layers of the neural network was another important part of the project. The Embedding layer helps represent words numerically, while the LSTM layer learns patterns from the sequence of words.

I also learned why callbacks are useful during model training. EarlyStopping prevents unnecessary training, while ReduceLROnPlateau adjusts the learning rate when the model stops making progress.

These steps helped me understand how different stages of a machine learning pipeline work together to produce a trained classification model.

## 15. Conclusion

In conclusion, this project helped me understand how deep learning can be used to classify email messages into spam and ham categories.

I started by importing the required libraries and loading the dataset into Google Colab. I explored the dataset, examined the distribution of the labels and applied downsampling to balance the two categories.

I then cleaned the email messages by removing unnecessary text, punctuation and stopwords. Word clouds were created to visualise the frequently occurring words in spam and ham emails.

After preparing the text, I converted the messages into numerical sequences through tokenisation and padding. I then divided the dataset into training and testing portions before building the deep learning model.

The model was developed using an Embedding layer, an LSTM layer and Dense layers. I trained the model using EarlyStopping and ReduceLROnPlateau callbacks and evaluated its performance using the testing data.

The final model achieved approximately 95.33% testing accuracy, showing that it was able to identify spam and genuine email messages with good performance on the test data.

Overall, this project improved my understanding of data preprocessing, text classification, neural networks, LSTM models, model training and evaluation. It also showed me how different machine learning techniques can be combined to solve a real-world problem such as identifying unwanted email messages.
