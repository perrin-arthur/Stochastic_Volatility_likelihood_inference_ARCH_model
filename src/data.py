"""Step 1: Synthetic SV simulator (Eq. 1, beta=1 parameterization) and real market returns loader (Eq. 8)."""

import numpy as np
import pandas as pd 
from .loader import fetch_close_prices

def simulating_sv(n,mu,phi,sigma_eta, seed=None) -> tuple[np.ndarray,np.ndarray]:

    rng = np.random.default_rng(seed)
    if abs(phi)>=1 or sigma_eta <=0:
            raise ValueError("phi must be less than 1 in absolute value and sigma_eta must be positive")

    h1 = rng.normal(mu,sigma_eta/np.sqrt(1-phi**2))
    y1 = rng.normal(0,np.exp(h1/2))
    h=np.zeros(n)
    h[0]=h1
    y=np.zeros(n)
    y[0]=y1
    
    for t in range(1,n):
        h_t = mu + phi*(h[t-1]- mu) + rng.normal(0,sigma_eta)
        y_t = rng.normal(0,np.exp(h_t/2))
        y[t] = y_t
        h[t] = h_t

    return y,h

def compute_returns(prices) -> np.ndarray:
    
    log_prices=np.log(np.asarray(prices,dtype=float))
    raw_returns=log_prices[1:]-log_prices[:-1]
    returns=100 *(raw_returns - np.mean(raw_returns))

    return returns
    
def load_market_data(ticker="^FTSE100",start="2008-01-01",end=pd.Timestamp.now().strftime("%Y-%m-%d")) -> pd.Series:
    prices = fetch_close_prices(ticker=ticker, start=start, end=end)
    data_returns = compute_returns(prices)
    return data_returns    
    

    