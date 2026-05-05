#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier


# In[6]:


df=pd.read_excel(r"C:\Users\AATWIK\Downloads\summer\Projects\Iris_ML\iris\flower.xlsx")


# In[7]:


df.head()


# In[10]:


from sklearn.model_selection import train_test_split


# In[16]:


x=df.drop("class",axis=1)
y=df["class"]

x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.2,random_state=42
)


# In[24]:


print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)


# In[26]:


y


# In[28]:


model=RandomForestClassifier()


# In[29]:


model.fit(x,y)


# In[30]:


predictions=model.predict([[5.8,2.7,5.1,1.9]])
predictions


# In[ ]:




