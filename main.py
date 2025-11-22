from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

# monkeypatch for sklearn compatibility (important: before joblib.load)
import sklearn.compose._column_transformer as _ct
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

import pandas as pd
import joblib

app = FastAPI()
templates = Jinja2Templates(directory="static")

# load model (pipeline preferred)
model = joblib.load("returning_customer_model.joblib")

@app.get("/", response_class=HTMLResponse)
def form_get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    Age: int = Form(...),
    Unit_Price: float = Form(...),
    Quantity: int = Form(...),
    Discount_Amount: float = Form(...),
    Total_Amount: float = Form(...),
    Session_Duration_Minutes: int = Form(...),
    Pages_Viewed: int = Form(...),
    Delivery_Time_Days: int = Form(...),
    Customer_Rating: float = Form(...),
    Gender: str = Form(...),
    City: str = Form(...),
    Product_Category: str = Form(...),
    Payment_Method: str = Form(...),
    Device_Type: str = Form(...),
):
    row = {
        "Age": Age,
        "Unit_Price": Unit_Price,
        "Quantity": Quantity,
        "Discount_Amount": Discount_Amount,
        "Total_Amount": Total_Amount,
        "Session_Duration_Minutes": Session_Duration_Minutes,
        "Pages_Viewed": Pages_Viewed,
        "Delivery_Time_Days": Delivery_Time_Days,
        "Customer_Rating": Customer_Rating,
        "Gender": Gender,
        "City": City,
        "Product_Category": Product_Category,
        "Payment_Method": Payment_Method,
        "Device_Type": Device_Type,
    }
    df = pd.DataFrame([row])
    try:
        pred = model.predict(df)
        result_text = str(pred[0])
    except Exception as e:
        result_text = f"Error: {e}"
    return templates.TemplateResponse("index.html", {"request": request, "result": result_text})
