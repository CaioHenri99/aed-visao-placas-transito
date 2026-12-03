# -*- coding: utf-8 -*-
"""Microsserviço de detecção de placas: o DetectorPlacas atrás de uma API HTTP.

    uvicorn servico:app --port 8000

Depois, a documentação interativa fica em http://localhost:8000/docs, onde dá para enviar uma
foto e ver a resposta. Os dois endpoints:

    GET  /saude    o serviço está no ar? qual modelo e qual limiar ele usa?
    POST /prever   envia uma imagem (campo "arquivo") e recebe as placas em JSON

O modelo é carregado uma vez, quando o serviço sobe, e não a cada requisição.
"""
from __future__ import annotations

import time
from dataclasses import asdict

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from inferir import DetectorPlacas

detector = DetectorPlacas()        # modelos/modelo_n2.onnx, com o limiar escolhido na validação

app = FastAPI(
    title="Detecção de placas de trânsito · CDI1021",
    version="1.0",
    description="Localiza placas de trânsito numa foto de câmera veicular e diz qual é cada uma, "
                "pelo código do CONTRAN. Modelo YOLO26s treinado no notebook da N2.",
)


@app.get("/saude")
def saude() -> dict:
    """Confirma que o serviço está no ar e diz com que modelo e limiar ele responde."""
    return {"status": "ok", "modelo": detector.arquivo.name, "entrada_px": detector.imgsz,
            "limiar_confianca": detector.limiar, "classes": len(detector.nomes)}


@app.post("/prever")
async def prever(arquivo: UploadFile = File(..., description="foto JPG, PNG, BMP ou WebP"),
                 limiar: float | None = Query(None, ge=0.0, le=1.0,
                                              description="confiança mínima (padrão: a da validação)")) -> dict:
    """Detecta as placas da imagem enviada."""
    dados = await arquivo.read()
    imagem = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR) if dados else None
    if imagem is None:
        raise HTTPException(status_code=400, detail="o arquivo enviado não é uma imagem legível")
    inicio = time.perf_counter()
    placas = detector.prever(imagem, limiar)
    return {"arquivo": arquivo.filename, "largura": int(imagem.shape[1]), "altura": int(imagem.shape[0]),
            "modelo": detector.arquivo.name, "limiar_confianca": detector.limiar if limiar is None else limiar,
            "placas": [asdict(p) for p in placas],
            "latencia_ms": round((time.perf_counter() - inicio) * 1000, 1)}
