import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

#Loading the data
df = pd.read_csv('Indian_IPO_Market_Data.csv')
print('First 5 rows: \n', df.head())
print('\nLast 5 rows: \n', df.tail())
print('\nShape of the dataset  (rows, columns): \n', df.shape)
print('\nInformation about columns: \n')
df.info()
print('\nSummary for Listing_Gains_Percent: \n', df['Listing_Gains_Percent'].describe())
print('\nSummary for all variables: \n', df.describe(include = 'all'))

#Exploring th data
print('\nEmpty variables in the dataset: \n', df.isnull().sum())
df['Listing_Gains_Profit'] = np.where(df['Listing_Gains_Percent'] > 0, 1, 0)
print('\n',df['Listing_Gains_Profit'].value_counts(normalize=True))
print('\nWe can see that about 55% of IPOs listed in profit.\n')

#Dataset after dropping variables without much influence on the prediction.
df = df.drop(['Date ', 'IPOName', 'Listing_Gains_Percent'], axis = 1)
print('\nNew dataset: \n')
df.info()

sns.countplot(x= 'Listing_Gains_Profit', data= df)
plt.title('Distribution of IPO Listing Profit Category')
plt.xlabel('Listing Profit (No = 0, Yes = 1)')
plt.ylabel('Frequency')
plt.show()

plt.figure(figsize = [8, 5])
sns.histplot(data = df, x = 'Issue_Price', bins = 50).set(title = 'Distribution of Issue Price', ylabel = 'Count')
plt.show()

plt.figure(figsize = [8, 5])
sns.histplot(data = df, x = 'Issue_Size', bins = 50).set(title = 'Distribution of Issue Size', ylabel = 'Count')
plt.show()

sns.boxplot(data = df, y = 'Issue_Size')
plt.title('Boxplot of Issue Size')
plt.show()

sns.boxplot(data = df, x = 'Listing_Gains_Profit', y = 'Issue_Price')
plt.title('Boxplot of Issue Price wrt Listing Gains Type')
plt.xlabel('Listing Profit (No = 0, Yes = 1)')
plt.show()

print(df.skew())

sns.boxplot(data = df, y = 'Subscription_QIB')
plt.title('Boxplot of Subscription QIB')
plt.show()

sns.scatterplot(data = df, x = 'Subscription_RII', y = 'Subscription_Total')
plt.title('Scatterplot btw Retail and Total IPO Subscriptions')
plt.show()

#Histograms and Boxplots show that outliers are present and might require treatment.
#Boxplot between Issue Price and Listing Gains Profit shows that there are more outliers for IPOs that listed a loss than the ones that listed a profit.

#Issue Size outliers
q11 = df['Issue_Size'].quantile(q=0.25)
q12 = df['Issue_Size'].quantile(q=0.75)
iqr1 = q12 - q11
lower1 = (q11 - 1.5 * iqr1)
upper1 = (q12 + 1.5 * iqr1)
print('\nIQR = ', iqr1, '\nLower = ', lower1, '\nUpper = ', upper1, sep = '')

df['Issue_Size'] = df['Issue_Size'].clip(lower1, upper1)
print('\n', df['Issue_Size'].describe())

#Subscription QIB outliers
q21 = df['Subscription_QIB'].quantile(q=0.25)
q22 = df['Subscription_QIB'].quantile(q=0.75)
iqr2 = q22 - q21
lower2 = (q21 - 1.5 * iqr2)
upper2 = (q22 + 1.5 * iqr2)
print('\nIQR = ', iqr2, '\nLower = ', lower2, '\nUpper = ', upper2, sep = '')

df['Subscription_QIB'] = df['Subscription_QIB'].clip(lower2, upper2)
print('\n', df['Subscription_QIB'].describe())

#Subscription HNI outliers
q31 = df['Subscription_HNI'].quantile(q=0.25)
q32 = df['Subscription_HNI'].quantile(q=0.75)
iqr3 = q32 - q31
lower3 = (q31 - 1.5 * iqr3)
upper3 = (q32 + 1.5 * iqr3)
print('\nIQR = ', iqr3, '\nLower = ', lower3, '\nUpper = ', upper3, sep = '')

df['Subscription_HNI'] = df['Subscription_HNI'].clip(lower3, upper3)
print('\n', df['Subscription_HNI'].describe())

#Subscription RII outliers
q41 = df['Subscription_RII'].quantile(q=0.25)
q42 = df['Subscription_RII'].quantile(q=0.75)
iqr4 = q42 - q41
lower4 = (q41 - 1.5 * iqr4)
upper4 = (q42 + 1.5 * iqr4)
print('\nIQR = ', iqr4, '\nLower = ', lower4, '\nUpper = ', upper4, sep = '')

df['Subscription_RII'] = df['Subscription_RII'].clip(lower4, upper4)
print('\n', df['Subscription_RII'].describe())

#Subscription Total outliers
q51 = df['Subscription_Total'].quantile(q=0.25)
q52 = df['Subscription_Total'].quantile(q=0.75)
iqr5 = q52 - q51
lower5 = (q51 - 1.5 * iqr5)
upper5 = (q52 + 1.5 * iqr5)
print('\nIQR = ', iqr5, '\nLower = ', lower5, '\nUpper = ', upper5, sep = '')

df['Subscription_Total'] = df['Subscription_Total'].clip(lower5, upper5)
print('\n', df['Subscription_Total'].describe())

#Setting Target and Predictor Variables
target_variable = ['Listing_Gains_Profit']
predictors = list(set(list(df.columns)) - set(target_variable))
df[predictors] = df[predictors] / df[predictors].max()
print(df.describe())

#Created an object for the dependent variable called target variable and for the independent variable called predictors
#which includes all the columns except Listing_Gains_Profit. Further, performed normalization on the predictors to avoid
#the influence of the difference in distribution of variables.

#Holdout Validation Approach
X = df[predictors].values
y = df[target_variable].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.30, random_state = 100)
print(X_train.shape, X_test.shape)
#We are using the holdout validation approach and have split the data in 70:30 ratio. 70% of the data will be used for
# training and testing will be done on 30%.

#Defining the model
tf.random.set_seed(100)
model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(32, input_shape = (X_train.shape[1], ), activation = 'relu'))
model.add(tf.keras.layers.Dense(16, activation = 'relu'))
model.add(tf.keras.layers.Dense(8, activation = 'relu'))
model.add(tf.keras.layers.Dense(4, activation = 'relu'))
model.add(tf.keras.layers.Dense(1, activation = 'sigmoid'))
#The model architecture has 4 layers with relu as the activation function. The output layer uses a sigmoid activation
#function which is optimal for binary classification.

#Compile and Train
model.compile(optimizer = tf.keras.optimizers.Adam(0.001), loss = tf.keras.losses.BinaryCrossentropy(), metrics = ['accuracy'])
print(model.summary())
model.fit(X_train, y_train, epochs = 250)

#Evaluate the Model
print(model.evaluate(X_train, y_train))
print(model.evaluate(X_test, y_test))

#The accuracy is approximately 74% on the training data and 68% on the testing data. Ideally, we want the accuracy to be higher.