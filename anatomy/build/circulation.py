"""Reduced closed-loop educational circulation. Time in s, volume mL, pressure mmHg."""
import json, math
from pathlib import Path
import numpy as np
NAMES=['RA','RV','PA','PV','LA','LV','SA','SV']
# Unstressed volume is arbitrary for the passive reservoirs; only excess volume sets pressure.
V0=np.array([8,10,50,100,8,10,650,2000],float)
E_MIN=np.array([.16,.055,1/4,1/20,.16,.065,1/1.6,1/90])
E_MAX=np.array([.48,.80,1/4,1/20,.48,2.3,1/1.6,1/90])
RES=np.array([.014,.012,.12,.025,.012,.009,.97,.045])
PERIOD=.84
def activation(phase,start,duration):
    t=(phase-start)%1/duration
    return math.sin(math.pi*t)**2 if t<1 else 0.
def system(t,volume):
    ph=(t/PERIOD)%1
    atr=activation(ph,.81,.19);vent=activation(ph,.025,.43)
    elast=E_MIN+(E_MAX-E_MIN)*[atr,vent,0,0,atr,vent,0,0]
    pressure=elast*(volume-V0)
    q=(pressure-np.roll(pressure,-1))/RES
    q[[0,1,4,5]]=np.maximum(0,q[[0,1,4,5]])
    return np.roll(q,1)-q,pressure,q
def simulate():
    v=V0+np.array([25,105,64,178,38,110,155,720]);initial=sum(v);dt=PERIOD/1600;trace=[]
    for beat in range(55):
        for i in range(1600):
            t=(beat+i/1600)*PERIOD;k,p,q=system(t,v)
            if beat==54 and i%8==0:trace.append([round(i/1600,4),*[round(x,4) for x in v],*[round(x,4) for x in p],*[round(x,4) for x in q]])
            v+=dt*system(t+dt/2,v+dt*k/2)[0]
    arr=np.array(trace);sv=arr[:,6].ptp() if np.__version__.startswith('1.') else np.ptp(arr[:,6]);out=(arr[:,22]*PERIOD/len(arr)).sum();pul=(arr[:,18]*PERIOD/len(arr)).sum()
    stats=dict(strokeMl=round(float(sv),1),cardiacOutputLMin=round(float(out)*60/PERIOD/1000,2),systemicPulmonaryDeltaMl=round(abs(float(out-pul)),4),volumeDriftMl=round(abs(sum(v)-initial),7),systolic=round(max(arr[:,15])),diastolic=round(min(arr[:,15])))
    assert stats['volumeDriftMl']<.001 and abs(out-pul)<.2 and 20<sv<150 and min(arr[:,22])>=0 and min(arr[:,18])>=0
    return dict(period=PERIOD,order=NAMES,trace=trace,stats=stats)
if __name__=='__main__':
    data=simulate();print(data['stats']);(Path(__file__).resolve().parents[1]/'data'/'circulation.json').write_text(json.dumps(data,separators=(',',':')))
