"""Step 1: Synthetic SV simulator (Eq. 1, beta=1 parameterization) and real market returns loader (Eq. 8)."""

import numpy as np
import pandas as pd 

def simulating_sv(n,mu,phi,sigma_eta, seed=None) -> tuple[np.ndarray,np.ndarray]:

    rng = np.random.default_rng(seed)
    
    h1 = rng.normal(mu,sigma_eta/np.sqrt(1-phi**2), size = n)
    y1 = rng.normal(0,np.exp(h1/2), size = n)
    h=np.zeros(n)
    h[0]=h1
    y=np.zeros(n)
    y[0]=y1
    for t in range(1,n):
        if abs(phi)>=1 or sigma_eta <=0:
            raise ValueError("phi must be less than 1 in absolute value and sigma_eta must be positive")
        h_t = mu + phi*(h[t-1]- mu) + rng.normal(0,sigma_eta)
        y_t = rng.normal(0,np.exp(h_t/2))
        y[t] = y_t
        h[t] = h_t

    return y,h

def compute_returns(prices) -> np.ndarray:
    n=len(prices)
    returns=np.zeros(n-1)
    for t in range(1,n):
        returns[t]=100*(np.log(prices[t])-np.log(prices[t-1]-(1/n)*np.sum(prices[1:n])-prices[1:n-1]))

    return returns
    
def load_market_data(file_path,ticker="^FTSE100") -> pd.Series:
    if file_path.endswith(".csv"): 
        data = pd.read_csv(file_path, index_col=0, parse_dates=True)
        data.columns = [col.replace("^", "") for col in data.columns]
        data_returns = compute_returns(data[ticker])

    return data_returns    
    

    