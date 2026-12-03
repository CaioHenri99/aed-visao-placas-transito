# -*- coding: utf-8 -*-
"""Testes do artefato de entrega (DetectorPlacas) e do microsserviço.

    python -m unittest discover -s tests -v

Usam imagens sintéticas, porque as fotos da base não são redistribuídas no repositório. A
verificação nas imagens reais de validação e de teste está no notebook entrega_producao.ipynb.
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import inferir  # noqa: E402


def cena_sintetica(largura: int = 1248, altura: int = 633) -> np.ndarray:
    """Estrada cinza, céu azul e duas formas com as cores de placas, para o modelo ter o que ver."""
    img = np.full((altura, largura, 3), (200, 170, 120), np.uint8)
    img[altura // 2:] = (90, 90, 90)
    cx, cy, r = int(largura * 0.7), int(altura * 0.4), max(8, altura // 25)
    cv2.circle(img, (cx, cy), r, (30, 30, 210), -1)
    cv2.circle(img, (cx, cy), int(r * 0.7), (245, 245, 245), -1)
    cv2.putText(img, "60", (cx - r // 2, cy + r // 4), cv2.FONT_HERSHEY_SIMPLEX, r / 40, (0, 0, 0), 2)
    pts = np.array([[int(largura * 0.3), cy - r], [int(largura * 0.3) + r, cy],
                    [int(largura * 0.3), cy + r], [int(largura * 0.3) - r, cy]], np.int32)
    cv2.fillPoly(img, [pts], (0, 200, 250))
    return img


class TestDetectorPlacas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = inferir.DetectorPlacas()

    def test_usa_o_modelo_exportado_e_o_limiar_da_validacao(self):
        self.assertEqual(self.detector.arquivo.suffix, ".onnx")
        self.assertAlmostEqual(self.detector.limiar, 0.41)
        self.assertEqual(len(self.detector.nomes), 27)

    def test_aceita_qualquer_tamanho_e_formato(self):
        cena = cena_sintetica()
        for imagem in (cena, cv2.resize(cena, (200, 200)), cv2.cvtColor(cena, cv2.COLOR_BGR2GRAY),
                       cv2.cvtColor(cena, cv2.COLOR_BGR2BGRA), cena[:, :700]):
            placas = self.detector.prever(imagem)
            self.assertIsInstance(placas, list)
            altura, largura = imagem.shape[:2]
            for p in placas:
                x0, y0, x1, y1 = p.caixa
                self.assertTrue(0 <= x0 <= x1 <= largura and 0 <= y0 <= y1 <= altura, p)
                self.assertGreaterEqual(p.confianca, self.detector.limiar)
                self.assertIn(p.classe, self.detector.nomes.values())

    def test_limiar_mais_baixo_devolve_mais_candidatos(self):
        cena = cena_sintetica()
        self.assertGreaterEqual(len(self.detector.prever(cena, limiar=0.01)), len(self.detector.prever(cena)))

    def test_recusa_entrada_invalida(self):
        with self.assertRaises(ValueError):
            self.detector.prever(np.zeros((100, 100, 3), np.float32))
        with self.assertRaises(ValueError):
            self.detector.prever(np.zeros((100, 100, 2), np.uint8))

    @unittest.skipUnless(inferir.ARQ_MODELO.exists(), "sem o modelo .pt")
    def test_onnx_da_os_mesmos_candidatos_que_o_pt(self):
        pt = inferir.DetectorPlacas(inferir.ARQ_MODELO)
        entrada = self.detector.preprocessar(cena_sintetica())
        a = inferir.executar_modelo(pt.modelo, entrada).cpu().numpy()
        b = inferir.executar_modelo(self.detector.modelo, entrada).cpu().numpy()
        self.assertEqual(a.shape, b.shape)
        if len(a):
            self.assertLess(np.abs(a[:, :4] - b[:, :4]).max(), 0.01)     # pixels
            self.assertLess(np.abs(a[:, 4] - b[:, 4]).max(), 1e-4)       # confiança
            np.testing.assert_array_equal(a[:, 5], b[:, 5])              # classe


class TestServico(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient

        import servico
        cls.cliente = TestClient(servico.app)

    def test_saude(self):
        r = self.cliente.get("/saude")
        self.assertEqual(r.status_code, 200)
        corpo = r.json()
        self.assertEqual(corpo["status"], "ok")
        self.assertEqual(corpo["modelo"], "modelo_n2.onnx")

    def test_prever_com_imagem(self):
        png = cv2.imencode(".png", cena_sintetica())[1].tobytes()
        r = self.cliente.post("/prever", files={"arquivo": ("cena.png", png, "image/png")})
        self.assertEqual(r.status_code, 200)
        corpo = r.json()
        self.assertEqual((corpo["largura"], corpo["altura"]), (1248, 633))
        self.assertIsInstance(corpo["placas"], list)
        self.assertGreater(corpo["latencia_ms"], 0)

    def test_arquivo_invalido_da_erro_400(self):
        r = self.cliente.post("/prever", files={"arquivo": ("x.txt", b"nao sou imagem", "text/plain")})
        self.assertEqual(r.status_code, 400)
        self.assertIn("imagem", r.json()["detail"])

    def test_limiar_fora_do_intervalo_da_erro_422(self):
        png = cv2.imencode(".png", cena_sintetica())[1].tobytes()
        r = self.cliente.post("/prever?limiar=1.5", files={"arquivo": ("cena.png", png, "image/png")})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
