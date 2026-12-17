"""Rebuild only the two midpoint inputs for checks and timing. Refuse changed arrays."""
import d2
expected={'P': 'da1a6fdb52ea5c98244afca0101c0fb8139ffc98344a5ba60a1e5e5e8ee36a77', 'F': '5bc262251fc06609c212a2b5b6c4708ea7b6273efdb260d1a143d32125cabeb1'}
d2.TRIAL.mkdir(exist_ok=True)
for law in "PF":
    target=d2.TRIAL/(law+"-CF-2000.npz")
    if target.is_file():
        with d2.np.load(target,allow_pickle=False) as z:
            model=d2.mn.Model(*(z[name] for name in d2.f.PARAMS))
    else:
        model,_=d2.f.train(1000,law,"F2c",7,1,steps=2000)
    if d2.whash(model)!=expected[law]:
        raise ValueError(f"{law} midpoint differs from archived float32 parameters")
    if not target.exists():
        d2.np.savez(target,**d2.weights(model))
    print("PASS",law,expected[law])
