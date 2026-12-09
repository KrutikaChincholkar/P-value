import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import scipy

# Read the BodyM dataset (make sure you've uploaded the csv file to session storage first)
file_path = "BodyM.csv"
df = pd.read_csv(file_path)
# Display the first few rows of the dataset
print(df.head())

# Create a scatter plot
sns.scatterplot(x='height_cm', y='waist', data=df, alpha=0.2, s=50)

# Add labels and title
plt.xlabel('Height')
plt.ylabel('Waist')
plt.title('Scatter Plot of Height vs Waist')

# Show the plot
plt.show()

print(df['height_cm'].corr(df['waist']))
print(scipy.stats.pearsonr(df['height_cm'],df['waist']))
print(scipy.stats.spearmanr(df['height_cm'],df['waist']))

# It's interesting to see the data plotted in rank space which is where Spearman is checking for linear correlations

# Convert values to ranks
height_ranks = df['height_cm'].rank()
waist_ranks = df['waist'].rank()

# Create scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(height_ranks, waist_ranks, alpha=0.2, s=50)
plt.xlabel('Height Rank')
plt.ylabel('Waist Rank')
plt.title('Scatter Plot in Rank Space')
plt.grid(True, alpha=0.3)
plt.show()

# To illustrate this even better, here's some data that lies perfectly on a nonlinear curve

import numpy as np
x = np.arange(-10,10,0.5)
# Create y with sigmoid relationship
y = 100 / (1 + np.exp(-x)) #+ np.random.normal(0, 2, len(x))
x = x+10
plt.figure(figsize=(6, 6))
plt.scatter(x, y, alpha=1, s=50)
plt.show()

# Now look at it in rank space!

df = pd.DataFrame({'x': x, 'y': y})
x_ranks = df['x'].rank()
y_ranks = df['y'].rank()

# Create scatter plot
plt.figure(figsize=(6, 6))
plt.scatter(x_ranks, y_ranks, alpha=1, s=50)
plt.show()

# Let's introduce one noisy point that doesn't lie on the line
x[20]=5.0

plt.figure(figsize=(6, 6))
plt.scatter(x, y, alpha=1, s=50)
plt.show()

df = pd.DataFrame({'x': x, 'y': y})
x_ranks = df['x'].rank()
y_ranks = df['y'].rank()

# Create scatter plot
plt.figure(figsize=(6, 6))
plt.scatter(x_ranks, y_ranks, alpha=1, s=50)
plt.show()

female_heights = df[df['gender'] == 'female']['height_cm']
uk_female_mean_height = 162.4
scipy.stats.ttest_1samp(female_heights,uk_female_mean_height)

# The p-value is below 5%. So we reject the null hypothesis. 
#This sample was not drawn from a normal distribution whose mean was 162.4cm 
#(perhaps the data was not collected in the UK or, if it was, the sample was somehow biased). 
#If we check the descriptives for female heights we can see the mean is quite different:

df[df['gender'] == 'female']['height_cm'].describe()

male_weights = df[df['gender'] == 'male']['weight_kg']
female_weights = df[df['gender'] == 'female']['weight_kg']
print(scipy.stats.ttest_ind(male_weights,female_weights))

print(df.groupby('gender')['weight_kg'].describe())

print(scipy.stats.mannwhitneyu(male_weights,female_weights))
#Performing the same test but using the Mann Whitney U test confirms our conclusion.

# Read the video game dataset
file_path = "all_games_cleaned.csv"
df = pd.read_csv(file_path)
# Convert date strings to date datatype
df['release_date'] = pd.to_datetime(df['release_date'],dayfirst=True)
# Display the first few rows of the dataset
print(df.head())

print(df['user_review'].describe())

range = df['user_review'].max()-df['user_review'].min()
print(range)

print(df['meta_score'].mean())

sns.histplot(df['meta_score'], bins=20, kde=False, color='blue')

sns.histplot(df['user_review'], bins=20, kde=False, color='blue')

sns.boxplot(y='meta_score', data=df)

sns.boxplot(y='user_review', data=df)

means = df.groupby('platform')['user_review'].mean()
means_sorted = means.sort_values(ascending=False)

# Plot the sorted Series as a bar chart
means_sorted.plot(kind='bar')

# Show the plot
plt.show()

df['disagreement'] = df['user_review']-df['meta_score']/10

# Create a scatter plot
sns.scatterplot(x='release_date', y='disagreement', data=df, alpha=0.7)

# Add labels and title
plt.xlabel('Date')
plt.ylabel('User/Critic disagreement')
plt.title('Scatter Plot of Date vs Disagreement')

# Show the plot
plt.show()

xbox_user = df[df['platform']=='Xbox One']['user_review']
ps4_user = df[df['platform']=='PlayStation 4']['user_review']
print('Xbox One')
print(xbox_user.describe())
print('PlayStation 4')
print(ps4_user.describe())

print(scipy.stats.ttest_ind(xbox_user,ps4_user))

sns.histplot(df[df['platform']=='Xbox One']['user_review'], bins=20, kde=False, color='blue')

print(scipy.stats.mannwhitneyu(xbox_user,ps4_user))

df['meta_score_rescaled'] = df['meta_score']/10
print(scipy.stats.mannwhitneyu(df['meta_score_rescaled'],df['user_review']))

print(scipy.stats.spearmanr(df['release_date'].astype('int64'),df['disagreement']))
