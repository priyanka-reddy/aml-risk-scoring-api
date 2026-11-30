import numpy as np
import pandas as pd

def apply_aml_scenarios(customer_df, transaction_df, seed=42):
    """Apply the final scenario-labelling implementation from notebook cells 19-25.

    The notebook's earlier scenario attempt (cells 12-18) was overwritten by
    the later implementation. This function preserves the later implementation.
    """
    np.random.seed(seed)
    tx=transaction_df.copy()
    tx['transaction_date']=pd.to_datetime(tx['transaction_date'])
    tx['aml_scenario']='Normal'; tx['is_suspicious']=0; tx['scenario_id']=None
    customer_ids=customer_df['customer_id'].tolist(); np.random.shuffle(customer_ids)
    structuring_customers=customer_ids[:100]
    cash_customers=customer_ids[100:200]
    international_customers=customer_ids[200:300]
    structuring_counter=1
    for customer_id in structuring_customers:
        group=tx[(tx.customer_id==customer_id)&(tx.cash_flag==1)].sort_values('transaction_date')
        if len(group)<3: continue
        selected=None
        for i in range(len(group)):
            start=group.iloc[i].transaction_date
            window=group[(group.transaction_date>=start)&(group.transaction_date<=start+pd.Timedelta(days=7))]
            if len(window)>=3:
                selected=window.head(3).index; break
        if selected is None: continue
        sid=f"STR{structuring_counter:04d}"; structuring_counter+=1
        tx.loc[selected,'transaction_type']='Cash Deposit'; tx.loc[selected,'cash_flag']=1
        tx.loc[selected,'amount']=np.random.uniform(80000,99000,size=3).round(2)
        tx.loc[selected,'aml_scenario']='Structuring'; tx.loc[selected,'is_suspicious']=1; tx.loc[selected,'scenario_id']=sid
    cash_business=customer_df[(customer_df.segment=='Cash Intensive Business') &
        (~customer_df.customer_id.isin(structuring_customers+international_customers))].customer_id.tolist()
    cash_counter=1
    for customer_id in cash_business[:100]:
        group=tx[(tx.customer_id==customer_id)&(tx.aml_scenario=='Normal')]
        if group.empty: continue
        idx=group.amount.idxmax(); unusual=max(500000,tx.loc[idx,'amount']*5)
        sid=f"CASH{cash_counter:04d}"; cash_counter+=1
        tx.loc[idx,'transaction_type']='Cash Deposit'; tx.loc[idx,'cash_flag']=1; tx.loc[idx,'amount']=unusual
        tx.loc[idx,'aml_scenario']='Unusual Cash Deposit'; tx.loc[idx,'is_suspicious']=1; tx.loc[idx,'scenario_id']=sid
    high_risk=['Panama','Cayman Islands']; intl_counter=1
    for customer_id in international_customers:
        group=tx[(tx.customer_id==customer_id)&(tx.aml_scenario=='Normal')]
        if group.empty: continue
        idx=group.amount.idxmax(); sid=f"INTL{intl_counter:04d}"; intl_counter+=1
        tx.loc[idx,'transaction_type']='International Transfer'; tx.loc[idx,'channel']='SWIFT'
        tx.loc[idx,'amount']=np.random.uniform(100000,1000000)
        tx.loc[idx,'counterparty_country']=np.random.choice(high_risk)
        tx.loc[idx,'international_flag']=1; tx.loc[idx,'aml_scenario']='High Risk Country Transfer'
        tx.loc[idx,'is_suspicious']=1; tx.loc[idx,'scenario_id']=sid
    # Validate the specific structuring constraints already checked in notebook cell 25.
    structuring=tx[tx.aml_scenario=='Structuring']
    for _,group in structuring.groupby('scenario_id'):
        dates=group.transaction_date.sort_values()
        assert len(group)>=3 and (dates.max()-dates.min()).days<=7
    return tx
