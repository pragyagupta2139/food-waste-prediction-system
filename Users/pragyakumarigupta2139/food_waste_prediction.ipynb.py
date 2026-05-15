#!/usr/bin/env python
# coding: utf-8

# In[1]:


df['date'] = pd.to_datetime(df['date'])
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month


# In[2]:


import pandas as pd

df = pd.read_csv("food_waste_canteen.csv")
df.head()


# In[3]:


# Convert date
df['date'] = pd.to_datetime(df['date'])

# Extract useful features
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month

# Handle missing values
df = df.dropna()


# In[4]:


print(df.columns)


# In[5]:


df.columns = df.columns.str.strip()


# In[6]:


df['date'] = pd.to_datetime(df['date'])
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month


# In[7]:


print(df.columns)


# In[8]:


df.columns = df.columns.str.strip()
print(df.columns)


# In[9]:


df['Date'] = pd.to_datetime(df['Date'])
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month


# In[10]:


df = pd.get_dummies(df, columns=['meal_type', 'menu_item', 'day_of_week'])


# In[11]:


df = pd.get_dummies(df, columns=['Meal', 'Canteen_Section', 'Food_Category'])


# In[12]:


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

X = df.drop(['Waste_Weight_kg', 'Date'], axis=1)
y = df['Waste_Weight_kg']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestRegressor(n_estimators=50)
model.fit(X_train, y_train)


# In[13]:


from sklearn.metrics import mean_absolute_error

preds = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, preds))


# In[14]:


Waste_Weight_kg


# In[15]:


import pandas as pd

df = pd.read_csv("food_waste_canteen.csv")

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

# Feature extraction
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month

# Encode categorical columns
df = pd.get_dummies(df, columns=['Meal', 'Canteen_Section', 'Food_Category'])

# Define X and y (REMOVE leakage column)
X = df.drop(['Waste_Weight_kg', 'Date', 'Cost_Loss'], axis=1)
y = df['Waste_Weight_kg']


# In[16]:


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestRegressor(n_estimators=50)
model.fit(X_train, y_train)


# In[17]:


from sklearn.metrics import mean_absolute_error

preds = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, preds))


# In[18]:


threshold = 2.0  # kg

for val in preds[:10]:
    if val > threshold:
        print(f"⚠️ High waste: {val:.2f} kg → Donate food")
    else:
        print(f"✅ Normal waste: {val:.2f} kg")


# In[19]:


results = X_test.copy()
results['Predicted_Waste'] = preds

donation_alerts = results[results['Predicted_Waste'] > 2.0]
donation_alerts.to_csv("donation_alerts.csv", index=False)


# In[20]:


import joblib
joblib.dump(model, "food_waste_model.pkl")

