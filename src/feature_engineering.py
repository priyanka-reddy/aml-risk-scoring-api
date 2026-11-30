import numpy as np
import pandas as pd

def build_customer_model_dataset(customers, transactions, geography):
    """Build customer-level AML features, retaining notebook feature definitions."""
    tx=transactions.copy(); cust=customers.copy()
    tx['transaction_date']=pd.to_datetime(tx['transaction_date'])
    tx=tx.merge(geography[['country','risk_score','high_risk_flag']],left_on='counterparty_country',right_on='country',how='left')
    tx=tx.rename(columns={'risk_score':'geography_risk_score','high_risk_flag':'high_risk_country_flag'}).drop(columns=['country'],errors='ignore')
    tx['geography_risk_score']=tx['geography_risk_score'].fillna(1)
    tx['high_risk_country_flag']=tx['high_risk_country_flag'].fillna(0)
    tx['log_amount']=np.log1p(tx['amount'])
    tx['cash_deposit_flag']=(tx.transaction_type=='Cash Deposit').astype(int)
    tx['international_transfer_flag']=(tx.transaction_type=='International Transfer').astype(int)
    tx['high_value_flag']=(tx.amount>=100000).astype(int)
    tx['sub_threshold_deposit_flag']=((tx.cash_deposit_flag==1)&(tx.amount>=80000)&(tx.amount<100000)).astype(int)
    features=tx.groupby('customer_id').agg(
        total_transactions=('transaction_id','count'), total_transaction_amount=('amount','sum'),
        average_transaction_amount=('amount','mean'), maximum_transaction_amount=('amount','max'),
        transaction_amount_std=('amount','std'), cash_transaction_count=('cash_flag','sum'),
        cash_deposit_count=('cash_deposit_flag','sum'), international_transaction_count=('international_flag','sum'),
        international_transfer_count=('international_transfer_flag','sum'),
        high_risk_country_transaction_count=('high_risk_country_flag','sum'),
        high_value_transaction_count=('high_value_flag','sum'),
        sub_threshold_deposit_count=('sub_threshold_deposit_flag','sum'), unique_beneficiaries=('beneficiary_id','nunique')).reset_index()
    for new, numerator in [('cash_transaction_ratio','cash_transaction_count'),('international_transaction_ratio','international_transaction_count'),
                           ('high_risk_country_ratio','high_risk_country_transaction_count'),('high_value_transaction_ratio','high_value_transaction_count')]:
        features[new]=features[numerator]/features['total_transactions'].replace(0,np.nan)
    struct=[]
    for cid,group in tx.groupby('customer_id'):
        deposits=group[group.cash_deposit_flag==1].sort_values('transaction_date')
        if len(deposits):
            series=pd.Series(1,index=pd.DatetimeIndex(deposits.transaction_date))
            max_7d=series.rolling('7D').sum().max()
        else: max_7d=0
        struct.append({'customer_id':cid,'max_cash_deposits_7d':max_7d})
    features=features.merge(pd.DataFrame(struct),on='customer_id',how='left')
    profile=cust[['customer_id','segment','occupation','age','annual_income','residence_country','pep_flag','adverse_media_flag','high_risk_occupation_flag','kyc_risk']]
    target=tx.groupby('customer_id').is_suspicious.max().reset_index().rename(columns={'is_suspicious':'suspicious_customer'})
    model=profile.merge(features,on='customer_id',how='left').merge(target,on='customer_id',how='left')
    numeric=model.select_dtypes(include='number').columns
    model[numeric]=model[numeric].fillna(0)
    # Customer-relative features (notebook cells 45-51).
    baseline=tx.groupby('customer_id').agg(customer_avg_amount=('amount','mean'),customer_median_amount=('amount','median'),customer_std_amount=('amount','std')).reset_index()
    baseline.customer_std_amount=baseline.customer_std_amount.fillna(0)
    tx=tx.merge(baseline,on='customer_id',how='left')
    tx['amount_to_customer_avg']=tx.amount/tx.customer_avg_amount.replace(0,np.nan)
    tx['amount_to_customer_median']=tx.amount/tx.customer_median_amount.replace(0,np.nan)
    tx['transaction_amount_zscore']=(tx.amount-tx.customer_avg_amount)/tx.customer_std_amount.replace(0,np.nan)
    cols=['amount_to_customer_avg','amount_to_customer_median','transaction_amount_zscore']
    tx[cols]=tx[cols].replace([np.inf,-np.inf],np.nan).fillna(0)
    cash=tx[tx.transaction_type=='Cash Deposit'].groupby('customer_id').agg(average_cash_deposit=('amount','mean'),median_cash_deposit=('amount','median')).reset_index()
    tx=tx.merge(cash,on='customer_id',how='left')
    tx['cash_deposit_to_customer_avg']=tx.amount/tx.average_cash_deposit.replace(0,np.nan)
    tx['cash_deposit_to_customer_median']=tx.amount/tx.median_cash_deposit.replace(0,np.nan)
    noncash=tx.transaction_type!='Cash Deposit'
    tx.loc[noncash,['cash_deposit_to_customer_avg','cash_deposit_to_customer_median']]=0
    ccols=['cash_deposit_to_customer_avg','cash_deposit_to_customer_median']
    tx[ccols]=tx[ccols].replace([np.inf,-np.inf],np.nan).fillna(0)
    tx['unusual_amount_flag']=(tx.transaction_amount_zscore>3).astype(int)
    tx['high_relative_amount_flag']=(tx.amount_to_customer_avg>3).astype(int)
    tx['unusual_cash_deposit_flag']=((tx.transaction_type=='Cash Deposit')&(tx.cash_deposit_to_customer_avg>3)).astype(int)
    relative=tx.groupby('customer_id').agg(max_transaction_zscore=('transaction_amount_zscore','max'),max_amount_to_customer_avg=('amount_to_customer_avg','max'),
        max_amount_to_customer_median=('amount_to_customer_median','max'),unusual_transaction_count=('unusual_amount_flag','sum'),
        high_relative_amount_count=('high_relative_amount_flag','sum'),unusual_cash_deposit_count=('unusual_cash_deposit_flag','sum'),
        max_cash_deposit_ratio=('cash_deposit_to_customer_avg','max')).reset_index()
    model=model.drop(columns=[c for c in relative.columns if c!='customer_id' and c in model.columns])
    model=model.merge(relative,on='customer_id',how='left')
    model[relative.columns.drop('customer_id')]=model[relative.columns.drop('customer_id')].fillna(0)
    return model,tx
