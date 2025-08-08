import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

#load your data
def load_data():
    df = pd.read_csv("residential_energy_usage.csv", parse_dates=["Date"])
    df=df.sort_values("Date").drop_duplicates("Date")
    df["Days"]=df["Date"].dt.day_name()
    return df 

#train the model
def train_model(df):
    df["Datess"]=df["Date"].dt.dayofyear
    x=df[["Datess"]]
    y=df["Appliance_Usage_kWh"]
    ml=LinearRegression()
    ml.fit(x,y)
    return ml

#future prediction
def future_prediction(ml,sd):
    fut_days=pd.DataFrame({"Datess":list(range(sd,sd+8))})
    fur_prd=ml.predict(fut_days)
    fut_df=pd.DataFrame(
        {"Fut_Datess":fut_days["Datess"],"Predicted Energy Usage": fur_prd})
    return fut_df

def plot_usage(df):
    plt.figure(figsize=(9,5))
    plt.plot(df["Date"],df["Appliance_Usage_kWh"],label="Daily Usage")
    plt.plot(df["Date"],df["Appliance_Usage_kWh"].rolling(window=7).mean(),label="Weekly Avg")

    plt.legend()
    plt.show()
    st.pyplot(plt)



#Streamlit
# st.set_page_config(page.title="💒Residential Energy Consumption⚡",layout="centered")
st.title("💒Residential Energy Consumption & Forecasting Dashboards⚡")
df=load_data()

st.header("Add Todays Usage")
with st.form("Enter form"):
    new_date=st.date_input("Date")
    new_usage=st.number_input("Energy usage",min_value=0.0,step=0.1)
    submit=st.form_submit_button("Add the entry")
    if submit:
        new_row = pd.DataFrame({"Date": [pd.to_datetime(new_date)],"Appliance_Usage_kWh": [new_usage],
        "Days":[pd.to_datetime(new_date).day_name()]})

        df_upd = pd.concat([df, new_row], ignore_index=True)
        df_upd.to_csv("residential_energy_usage.csv",index=False)
        

st.header("Energy Usage Trend")
plot_usage(df)

st.header("Next 7 Days Prediction")
ml=train_model(df)
sd=df["Date"].dt.dayofyear.max()
st.dataframe(future_prediction(ml,sd+1))

def average():
    df["7days_avg"]=df["Appliance_Usage_kWh"].rolling(window=7).mean()
    st.dataframe(df)
    plt.figure(figsize=(14,5))
    plt.bar(df["Days"],df["7days_avg"],label="7 days average",color="lightblue")
    plt.legend()
    st.pyplot(plt)

st.header("7 days average")
average()

df["Date"] = pd.to_datetime(df["Date"])
def delete(df):
    del_inp = st.date_input("Enter date to delete")
    if st.button("Delete"):
        df_up = df[df["Date"] != pd.to_datetime(del_inp)]
        # df_up=pd.concat([df,del_],ignore_index=True)
        df_up.to_csv("residential_energy_usage.csv",index=False)
        st.dataframe(df_up)

delete(df)