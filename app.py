from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
import pandas as pd
import joblib

app = FastAPI()

# load model
model = joblib.load('DTmodel.pkl')

# static files
app.mount('/static', StaticFiles(directory='static'), name='static')

# templates = Jinja2Templates(directory='templates')



BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


@app.get('/', response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        'index.html',
        {
            'request': request,
            'prediction': None
        } )


@app.post('/predict', response_class=HTMLResponse)
async def predict(
    request: Request,

    Age: int = Form(...),
    Gender: str = Form(...),
    Occupation: str = Form(...),
    Obesity_Class: str = Form(...),
    Waist_Circumference: float = Form(...),
    Diet_Quality: str = Form(...),
    Physical_Activity: str = Form(...),
    Sleep_Hours: float = Form(...),
    Smoking_Status: str = Form(...),
    Alcohol_Consumption: str = Form(...),
    Sym_Fatigue: int = Form(...),
    Sym_Jaundice: int = Form(...),
    Sym_Abdominal_Pain: int = Form(...),
    Sym_Itching: int = Form(...),
    Sym_Ascites: int = Form(...),
    Sym_Dark_Urine: int = Form(...),
    Sym_Weight_Loss: int = Form(...),

    Comorb_Diabetes: int = Form(...),
    Comorb_Hypertension: int = Form(...),
    Comorb_Genetic_History: int = Form(...),

    ALT: float = Form(...),
    AST: float = Form(...),
    Bilirubin: float = Form(...),
    Albumin: float = Form(...),
    Platelets: int = Form(...),
    Alk_Phosphatase: int = Form(...),
    GGT: int = Form(...),
    Triglycerides: int = Form(...),
    INR: float = Form(...),

    Medication_History: str = Form(...)
    ):
    data = pd.DataFrame([
        {
            'Age': Age,
            'Gender': Gender,
            'Occupation': Occupation,
            'Obesity_Class': Obesity_Class,
            'Waist_Circumference': Waist_Circumference,
            'Diet_Quality': Diet_Quality,
            'Physical_Activity': Physical_Activity,
            'Sleep_Hours': Sleep_Hours,
            'Smoking_Status': Smoking_Status,
            'Alcohol_Consumption': Alcohol_Consumption,
            'Sym_Fatigue': Sym_Fatigue,
            'Sym_Jaundice': Sym_Jaundice,
            'Sym_Abdominal_Pain': Sym_Abdominal_Pain,
            'Sym_Itching': Sym_Itching,
            'Sym_Ascites': Sym_Ascites,
            'Sym_Dark_Urine': Sym_Dark_Urine,
            'Sym_Weight_Loss': Sym_Weight_Loss,
            'Comorb_Diabetes': Comorb_Diabetes,
            'Comorb_Hypertension': Comorb_Hypertension,
            'Comorb_Genetic_History': Comorb_Genetic_History,
            'ALT': ALT,
            'AST': AST,
            'Bilirubin': Bilirubin,'Albumin': Albumin,
            'Platelets': Platelets,
            'Alk_Phosphatase': Alk_Phosphatase,
            'GGT': GGT,
            'Triglycerides': Triglycerides,
            'INR': INR,
            'Medication_History': Medication_History
        }
    ])

    prediction = model.predict(data)[0]

    return templates.TemplateResponse(
        'index.html',
        {
            'request': request,
            'prediction': prediction
        }
    )