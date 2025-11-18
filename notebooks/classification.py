#!/usr/bin/env python
# coding: utf-8

# In[82]:


from numpy import dtype
from sklearn.datasets import make_circles
import matplotlib.pyplot as plt
import pandas as pd


# In[83]:


n_sample = 1000
x,y = make_circles(n_sample,
                   noise=.005,
                   random_state=42)


# In[84]:


df = pd.DataFrame({
    'x1': x[:,0],
    'x2': x[:,1],
    'y': y
})
df


# In[85]:


plt.scatter(df['x1'], df['x2'],c=df['y'])


# ### turning data into tensor

# In[86]:


import torch
import torch.nn as nn
torch.__version__
device = "cuda" if torch.cuda.is_available() else 'cpu'


# In[87]:


x = torch.from_numpy(x).float().to(device)
y = torch.from_numpy(y).float().to(device)


# In[88]:


x.dtype,y.dtype,type(x),type(y)


# ### spliting data for testing and traing

# In[89]:


from sklearn.model_selection import train_test_split


# In[90]:


x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)


# ### building neural network with easy way

# In[91]:


device = "cuda" if torch.cuda.is_available() else 'cpu'


# In[92]:


class CircleNetworkV0(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2,out_features=5)
        self.layer_2 = nn.Linear(in_features=5,out_features=4)
        self.layer_3 = nn.Linear(in_features=4,out_features=1)
    def forward(self,x):
        out = self.layer_1(x)
        out = self.layer_2(out)
        out = self.layer_3(out)
        return out


# In[93]:


model_v0 = CircleNetworkV0().to(device)
model_v0


# In[94]:


print(model_v0.state_dict())


# ### creating same model Sequential class

# In[95]:


CircleNetworkV1 = nn.Sequential(
    nn.Linear(in_features=2,out_features=50),
    nn.ReLU(),
    nn.Linear(in_features=50,out_features=4),
    nn.ReLU(),
    nn.Linear(in_features=4,out_features=50),
    nn.ReLU(),
    nn.Linear(in_features=50,out_features=4),
    nn.ReLU(),
    nn.Linear(in_features=4,out_features=1)
).to(device)
CircleNetworkV1


# In[96]:


### model in class method
class CircleModelWithRelu(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2,out_features=10)
        self.layer_2 = nn.Linear(in_features=10,out_features=5)
        self.layer_3 = nn.Linear(in_features=5,out_features=1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    def forward(self,x):
        out = self.layer_1(x)
        out = self.relu(out)
        out = self.layer_2(out)
        out = self.relu(out)
        out = self.layer_3(out)
        out = self.sigmoid(out)
        return out


# ### creating loss function and optimizer for classification

# In[97]:


loss_func = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(CircleNetworkV1.parameters(),lr=0.01)


# In[98]:


### train and testing loop
from sklearn.metrics import accuracy_score
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CircleNetworkV1 = CircleNetworkV1.to(device)
x_train,y_train = x_train.to(device),y_train.to(device)
x_test,y_test = x_test.to(device),y_test.to(device)
epochs = 500

epochs_count = []
train_losses = []
test_losses = []
for epoch in range(epochs):
    CircleNetworkV1.train()

    y_pred = CircleNetworkV1(x_train).squeeze()

    optimizer.zero_grad()

    loss = loss_func.forward(y_pred, y_train)

    loss.backward()

    optimizer.step()

    ## testing
    CircleNetworkV1.eval()
    with torch.inference_mode():
        y_pred = CircleNetworkV1(x_test).squeeze()
        test_loss = loss_func.forward(y_pred, y_test)
        epochs_count.append(epoch)
        train_losses.append(loss.item())
        test_losses.append(test_loss.item())
    if epoch%10 == 0:
        print(f"epoch {epoch} | loss {loss} | test loss: {test_loss}")



# In[99]:


import requests
request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/refs/heads/main/helper_functions.py")
with open("../helper_functions.py","wb") as f:
    f.write(request.content)


# In[100]:


from helper_functions import plot_decision_boundary
plt.figure(figsize=(15,8))
plt.subplot(1,2,1)
plt.title("train")
plot_decision_boundary(CircleNetworkV1,x_train,y_train)
plt.subplot(1,2,2)
plt.title("test")
plot_decision_boundary(CircleNetworkV1,x_test,y_test)
plt.show()


# In[101]:


plt.plot(epochs_count,train_losses,test_losses)


# ### run same model with class

# In[102]:


circle_model_v2 = CircleModelWithRelu()
circle_model_v2.to(device)


# In[103]:


loss_func = nn.BCELoss()
optimizer = torch.optim.Adam(circle_model_v2.parameters(),lr=0.01)


# In[104]:


### train and testing loop
from sklearn.metrics import accuracy_score
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x_train,y_train = x_train.to(device),y_train.to(device)
x_test,y_test = x_test.to(device),y_test.to(device)
epochs = 500

epochs_count = []
train_losses = []
test_losses = []
for epoch in range(epochs):
    circle_model_v2.train()

    y_pred = circle_model_v2(x_train).squeeze()

    optimizer.zero_grad()

    loss = loss_func.forward(y_pred, y_train)

    loss.backward()

    optimizer.step()

    ## testing
    CircleNetworkV1.eval()
    with torch.inference_mode():
        y_pred = circle_model_v2(x_test).squeeze()
        test_loss = loss_func.forward(y_pred, y_test)
        epochs_count.append(epoch)
        train_losses.append(loss.item())
        test_losses.append(test_loss.item())
    if epoch%10 == 0:
        print(f"epoch {epoch} | loss {loss} | test loss: {test_loss}")



# In[105]:


from helper_functions import plot_decision_boundary
plt.figure(figsize=(15,8))
plt.subplot(1,2,1)
plt.title("train")
plot_decision_boundary(circle_model_v2,x_train,y_train)
plt.subplot(1,2,2)
plt.title("test")
plot_decision_boundary(circle_model_v2,x_test,y_test)
plt.show()


# In[ ]:




