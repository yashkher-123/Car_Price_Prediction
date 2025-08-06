Predicting car price using a fully connected neural network
Project made 8-5-2025

The goal of this project was to get more practice with creating neural networks. More specifically, I wanted to work with categorical data and one-hot encodings for features with multiple different categories.

Libraries used: pandas, numpy, matplotlib, keras, seaborn, sklearn

Dataset used: https://www.kaggle.com/datasets/imgowthamg/car-price?select=CarPrice_Assignment.csv - Car Price by Gowtham G

Dataset info:

Columns: car company, fuel type, aspiration, number of doors, body style, drive wheel type, engine location, dimensions (wheelbase, length, width, height), weight, engine type, cylinder count, engine size, fuel system, engine specifications (bore ratio, stroke, compression ratio, horsepower, peak RPM), mileage (city and highway), and price.
My goal with this project was not to make a perfect model but to understad how to implement one-hot encodings on real datasets. The features I chose were "fueltype","doornumber","carbody","horsepower", and "peakrpm" to get a mix of numerical and categorical data, and the label of course is price.

EDA and Preprocessing:

I first dropped all columns except those listed above. There were no missing values in the daatset, and the dataset had a total of 205 rows.
Next, I made a pairplot comparing all of the features to the label. I found that in the dataset, there were a lot more gas cars than diesel cars, more four door cars than two door cars, most cars were sedans, and that horsepower had positive correlation with the price.
Looking at the distributions ofthe features using histograms showed this more clearly, and it also showed that there were no outliers in the data.

Next, I used pandas.get_dummies() to encode only the categorical features, and I dropped the first category in the encoding. Then, I split up the dataset so that there was one dataset with only the categorical encoded features and another dataset had everything else.
After that, I normalized the horsepower and peakrpm features using the standard scaler.
I concatenated the numerical features, encoded categorical features, and the price labels to make one dataset that I can feed into the model.
Then, shuffled the dataset and split the data into 80% training and 20% testing.

Model Creation:

I created the network with 4 hidden layers with 128, 64, 32, and 8 nodes respectively.
All layers used ReLU activation. The model was trained to reduce mse loss and used the Adam optimizer.
Batch size of 32 with 100 epochs.
I needed to be careful to prevent the model from overfitting because it's training on a small dataset.

Model evaluation:

Test MSE: 22794748.00  Test MAE: 3542.66, Training MSE: 20750148.00  Training MAE: 3383.16.
Looking at the mae, the model did reasonably well because the average price of a car in the dataset is $13,000 and the std is 8000, meaning there is a lot of variance in the data. Safe to say the model did not overfit because the test and training metrics are very similar. When I increased the epochs to 200 instead of 100, the training loss decreased sigificantly while the test loss increased.
If the dataset was bigger, then I think the model would perform much better, especially because the test dataset is less than 50 examples.
 