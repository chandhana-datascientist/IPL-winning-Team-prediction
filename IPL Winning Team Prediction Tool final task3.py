#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

def load_data():
    # Tiny sample data: team1, team2, toss_winner, venue, winner
    data = {
        'team1': ['MI', 'RCB', 'CSK', 'KKR', 'SRH', 'MI', 'RCB', 'CSK'],
        'team2': ['RCB', 'MI', 'KKR', 'CSK', 'MI', 'SRH', 'KKR', 'SRH'],
        'toss_winner': ['MI', 'RCB', 'CSK', 'KKR', 'SRH', 'SRH', 'RCB', 'CSK'],
        'venue': ['Mumbai', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 'Mumbai', 'Bangalore', 'Chennai'],
        'winner': ['MI', 'RCB', 'CSK', 'KKR', 'MI', 'SRH', 'RCB', 'CSK']
    }
    return pd.DataFrame(data)

def prep_df(df):
    df2 = df.copy()
    cols = ['team1', 'team2', 'toss_winner', 'venue', 'winner']
    encoders = {}
    for c in cols:
        le = LabelEncoder()
        df2[c] = le.fit_transform(df2[c])
        encoders[c] = le
    return df2, encoders

def train_mod(df2):
    X = df2.drop(columns=['winner'])
    y = df2['winner']
    mod = RandomForestClassifier(random_state=22)
    mod.fit(X, y)
    return mod

def get_input(enc):
    print("Enter match details:")
    t1 = input("Team 1 (MI/RCB/CSK/KKR/SRH): ").strip().upper()
    t2 = input("Team 2 (MI/RCB/CSK/KKR/SRH): ").strip().upper()
    toss = input("Toss winner (MI/RCB/CSK/KKR/SRH): ").strip().upper()
    venue = input("Venue (Mumbai/Bangalore/Chennai/Kolkata/Hyderabad): ").strip().title()

    try:
        t1_enc = enc['team1'].transform([t1])[0]
        t2_enc = enc['team2'].transform([t2])[0]
        toss_enc = enc['toss_winner'].transform([toss])[0]
        venue_enc = enc['venue'].transform([venue])[0]
    except:
        print("Invalid input. Use exact names given in brackets.")
        return None
    
    return pd.DataFrame({'team1':[t1_enc], 'team2':[t2_enc], 'toss_winner':[toss_enc], 'venue':[venue_enc]})

def main():
    df = load_data()
    df2, enc = prep_df(df)
    mod = train_mod(df2)
    
    inp = get_input(enc)
    if inp is None:
        return
    
    pred_enc = mod.predict(inp)[0]
    winner = enc['winner'].inverse_transform([pred_enc])[0]
    
    print(f"\nPredicted winner: {winner}")

if __name__ == "__main__":
    main()


# In[ ]:




