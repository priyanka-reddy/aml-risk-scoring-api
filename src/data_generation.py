import random
import numpy as np
import pandas as pd
from faker import Faker

SEGMENTS = {
    "Retail Salaried": 0.55, "Self Employed": 0.15, "SME": 0.15,
    "Corporate": 0.05, "Private Banking": 0.05, "Cash Intensive Business": 0.05,
}
OCCUPATIONS = {
    "Retail Salaried": ["Software Engineer", "Teacher", "Doctor", "Government Employee", "Bank Employee", "Professor"],
    "Self Employed": ["Consultant", "Lawyer", "Architect", "Freelancer", "Chartered Accountant"],
    "SME": ["Restaurant", "Trader", "Manufacturer", "Distributor", "Wholesaler"],
    "Corporate": ["Large Enterprise"],
    "Private Banking": ["Investor", "Business Owner", "Executive"],
    "Cash Intensive Business": ["Jewellery", "Hotel", "Petrol Pump", "Liquor Store", "Supermarket"],
}
INCOME_RANGES = {
    "Retail Salaried": (400000, 2500000), "Self Employed": (500000, 4000000),
    "SME": (2000000, 20000000), "Corporate": (50000000, 1000000000),
    "Private Banking": (10000000, 200000000), "Cash Intensive Business": (2000000, 50000000),
}
COUNTRIES = ["India", "USA", "UK", "Singapore", "UAE", "Germany", "Canada", "Hong Kong", "Panama", "Cayman Islands"]
COUNTRY_WEIGHTS = [0.80, 0.03, 0.03, 0.03, 0.03, 0.03, 0.02, 0.01, 0.01, 0.01]
HIGH_RISK_COUNTRIES = ["Panama", "Cayman Islands"]
SEGMENT_BEHAVIOR = {
    "Retail Salaried": {"avg_transactions":18,"median_amount":3000,"cash_probability":0.10,"international_probability":0.01},
    "Self Employed": {"avg_transactions":25,"median_amount":8000,"cash_probability":0.15,"international_probability":0.04},
    "SME": {"avg_transactions":55,"median_amount":25000,"cash_probability":0.20,"international_probability":0.10},
    "Corporate": {"avg_transactions":100,"median_amount":100000,"cash_probability":0.03,"international_probability":0.30},
    "Private Banking": {"avg_transactions":30,"median_amount":75000,"cash_probability":0.05,"international_probability":0.20},
    "Cash Intensive Business": {"avg_transactions":60,"median_amount":15000,"cash_probability":0.45,"international_probability":0.05},
}
TRANSACTION_TYPES = {
    "Retail Salaried": ["Salary","UPI Transfer","Card Payment","Utility Payment","Cash Withdrawal","Domestic Transfer"],
    "Self Employed": ["Client Payment","Vendor Payment","Cash Deposit","Cash Withdrawal","Domestic Transfer","Utility Payment"],
    "SME": ["Vendor Payment","Customer Receipt","Cash Deposit","Cash Withdrawal","Payroll","GST Payment","Domestic Transfer"],
    "Corporate": ["Vendor Payment","Payroll","International Transfer","Treasury Transfer","GST Payment","Domestic Transfer"],
    "Private Banking": ["Investment","International Transfer","Domestic Transfer","Card Payment","Cash Withdrawal"],
    "Cash Intensive Business": ["Cash Deposit","Cash Withdrawal","Vendor Payment","Customer Receipt","Domestic Transfer"],
}
TRANSACTION_WEIGHTS = {
    "Retail Salaried":[.15,.25,.25,.15,.10,.10], "Self Employed":[.20,.20,.15,.10,.20,.15],
    "SME":[.25,.20,.15,.08,.12,.10,.10], "Corporate":[.25,.20,.20,.15,.05,.15],
    "Private Banking":[.25,.20,.20,.20,.15], "Cash Intensive Business":[.30,.10,.20,.10,.30],
}
CHANNELS = ["Branch","ATM","Mobile Banking","Internet Banking","UPI","POS","SWIFT"]
COUNTERPARTY_COUNTRIES = COUNTRIES.copy()
MERCHANT_CATEGORIES = ["Retail","Utilities","Healthcare","Travel","Education","Wholesale","Manufacturing","Food","Investment","Other"]

def generate_customers(n_customers=10000, seed=42):
    """Generate the synthetic customer master using the notebook's original rules."""
    random.seed(seed); np.random.seed(seed)
    fake=Faker(); Faker.seed(seed)
    rows=[]
    for i in range(1,n_customers+1):
        segment=np.random.choice(list(SEGMENTS),p=list(SEGMENTS.values()))
        occupation=random.choice(OCCUPATIONS[segment])
        income=random.randint(*INCOME_RANGES[segment])
        country=np.random.choice(COUNTRIES,p=COUNTRY_WEIGHTS)
        age=random.randint(21,75)
        onboarding=fake.date_between(start_date='-5y',end_date='today')
        pep=int(np.random.choice([0,1],p=[.99,.01]))
        adverse=int(np.random.choice([0,1],p=[.985,.015]))
        high_occ=int(segment=="Cash Intensive Business")
        if pep or adverse or high_occ: kyc="High"
        elif country in HIGH_RISK_COUNTRIES: kyc="Medium"
        else: kyc="Low"
        rows.append({"customer_id":f"CUST{i:06d}","segment":segment,"occupation":occupation,"age":age,
                     "annual_income":income,"residence_country":country,"pep_flag":pep,
                     "adverse_media_flag":adverse,"high_risk_occupation_flag":high_occ,
                     "kyc_risk":kyc,"onboarding_date":onboarding})
    return pd.DataFrame(rows)

def generate_transactions(customer_df, seed=42, start_date="2024-01-01", end_date=None):
    """Generate customer-segment-driven transactions using the notebook's distributions."""
    np.random.seed(seed)
    end=pd.Timestamp.today().normalize() if end_date is None else pd.Timestamp(end_date)
    start=pd.Timestamp(start_date)
    rows=[]; counter=1
    for _,customer in customer_df.iterrows():
        segment=customer['segment']; behavior=SEGMENT_BEHAVIOR[segment]
        n=int(np.random.poisson(behavior['avg_transactions']))
        onboarding=pd.to_datetime(customer['onboarding_date'])
        earliest=max(start,onboarding)
        if earliest>end: continue
        span=(end-earliest).days
        dates=earliest+pd.to_timedelta(np.random.randint(0,span+1,n),unit='D')
        for dt in dates:
            amount=round(float(np.random.lognormal(np.log(behavior['median_amount']),.8)),2)
            cash=int(np.random.binomial(1,behavior['cash_probability']))
            intl=int(np.random.binomial(1,behavior['international_probability']))
            txn_type=np.random.choice(TRANSACTION_TYPES[segment],p=TRANSACTION_WEIGHTS[segment])
            if txn_type=="Cash Deposit": channel="Branch"
            elif txn_type=="Cash Withdrawal": channel="ATM"
            elif txn_type=="International Transfer": channel="SWIFT"
            else: channel=np.random.choice(CHANNELS,p=[.10,.10,.25,.15,.25,.15,0.0])
            country=np.random.choice(COUNTERPARTY_COUNTRIES[1:]) if intl else customer['residence_country']
            rows.append({"transaction_id":f"TXN{counter:09d}","customer_id":customer['customer_id'],
                         "transaction_date":dt,"amount":amount,"transaction_type":txn_type,"channel":channel,
                         "counterparty_country":country,"merchant_category":np.random.choice(MERCHANT_CATEGORIES),
                         "cash_flag":cash,"international_flag":intl,
                         "beneficiary_id":f"BEN_{customer['customer_id']}_{np.random.randint(1,20):03d}",
                         "device_id":f"DEV_{customer['customer_id']}_{np.random.randint(1,4):02d}"})
            counter+=1
    return pd.DataFrame(rows)

def generate_geography_risk():
    rows=[["India","Low",1,0],["USA","Low",1,0],["UK","Low",1,0],["Singapore","Low",1,0],
          ["Germany","Low",1,0],["Canada","Low",1,0],["UAE","Medium",3,0],["Hong Kong","Medium",3,0],
          ["Panama","High",5,1],["Cayman Islands","High",5,1]]
    return pd.DataFrame(rows,columns=["country","country_risk","risk_score","high_risk_flag"])

def generate_alert_history(customer_df, transaction_df, seed=42):
    """Generate the historical alert table from the notebook's logic."""
    np.random.seed(seed)
    alert_types=["Unusual Cash Deposits","Structuring","High Risk Country Transfer","Large Transaction","Dormant Account Activity","Unusual Transaction Frequency"]
    n_alerts=int(len(customer_df)*.05)
    selected=customer_df.sample(n=min(n_alerts,len(customer_df)),random_state=seed)
    rows=[]
    for _,customer in selected.iterrows():
        alert_type=np.random.choice(alert_types)
        if alert_type in ["Structuring","High Risk Country Transfer"]:
            risk=np.random.choice(["Medium","High"],p=[.30,.70])
        else: risk=np.random.choice(["Low","Medium","High"],p=[.20,.50,.30])
        status=np.random.choice(["Open","Under Review","Closed"],p=[.20,.30,.50])
        confirmed=int(np.random.binomial(1,.40 if risk=="High" else (.15 if risk=="Medium" else .05)))
        tx=transaction_df[transaction_df.customer_id==customer.customer_id]
        if tx.empty: continue
        dates=pd.to_datetime(tx.transaction_date); lo,hi=dates.min(),dates.max()
        alert_date=lo+pd.Timedelta(days=np.random.randint(0,max(1,(hi-lo).days+1)))
        rows.append({"alert_id":f"ALT{len(rows)+1:06d}","customer_id":customer.customer_id,"alert_date":alert_date,
                     "alert_type":alert_type,"risk_level":risk,"alert_status":status,"confirmed_suspicious":confirmed})
    return pd.DataFrame(rows)
