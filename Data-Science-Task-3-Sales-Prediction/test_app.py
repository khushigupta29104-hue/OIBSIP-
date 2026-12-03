"""Smoke test: renders every dashboard page and submits predictions.
Run from the project root:  python test_app.py"""
from streamlit.testing.v1 import AppTest
import pandas as pd
at = AppTest.from_file("app.py", default_timeout=120).run()
assert not at.exception, at.exception
pages = ["Home","About Project","Dataset Explorer","Sales Analysis","Sales Prediction","Model Comparison","Business Insights"]
for p in pages:
    at.session_state["nav"] = p
    at.run()
    print(f"{p:20s} exceptions={len(at.exception)} errors={len(at.error)} charts?")
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
# nav buttons on home
at.session_state["nav"]="Home"; at.run()
btn=[b for b in at.button if b.key=="home_go_Sales Prediction"][0]; btn.click(); at.run()
print("home button ->", at.session_state["nav"]); assert at.session_state["nav"]=="Sales Prediction"
# prediction submit
def submit(tv,radio,news):
    ni=at.number_input; ni[0].set_value(tv); ni[1].set_value(radio); ni[2].set_value(news)
    [b for b in at.button if "Predict" in b.label][0].click(); at.run()
submit(230.1,37.8,69.2)
print("pred1 hist:", at.session_state["history"][-1])
submit(100,20,10)
submit(0,0,0)
print("n history:", len(at.session_state["history"]))
submit(900,10,10)   # > 3x max TV (296.4*3=889) -> blocked
print("blocked errors:", [e.value[:90] for e in at.error])
submit(50,200,10)   # radio above data max -> warning path
print("history after blocked:", len(at.session_state["history"]))
# every page after interactions
for p in pages:
    at.session_state["nav"]=p; at.run(); assert not at.exception, p
print("ALL PAGES OK")
