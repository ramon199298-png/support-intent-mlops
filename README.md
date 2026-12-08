# Plataforma MLOps: soporte al cliente con ML clásico + LLMOps

Plataforma end-to-end para entrenar, registrar, desplegar y monitorear modelos
de atención al cliente, usando el dataset
[Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
(26.8k mensajes de cliente, 27 intents, 10 categorías).

- **Modelo clásico:** clasificador de *intent* (TF-IDF + regresión logística) que enruta cada mensaje.
- **LLM (Fase 3):** genera la respuesta al cliente con RAG, servido con vLLM.

## Estado por fases

| Fase | Contenido | Estado |
|------|-----------|--------|
| 1 | MLflow (Postgres) local, validación de datos, entrenamiento, quality gate, registry con aliases, CI | ✅ |
| 2a | kind + KServe (Knative): predictor custom, canary, promote y rollback | ✅ |
| 2b | Kubeflow Pipelines: el entrenamiento como pipeline en el cluster | ⏳ |
| 3 | vLLM, RAG, prompts y evaluación en MLflow, tracing | ⏳ |
| 4 | SageMaker y Azure ML con Terraform | ⏳ |
| 5 | Monitoreo, drift (Evidently), reentrenamiento, ArgoCD | ⏳ |

## Arquitectura (Fase 1)

```
 Hugging Face ──make data──▶ data/raw/*.csv
                                  │
                                  ▼
                    ┌─────────────────────────────┐
                    │ support_intent.train        │
                    │ 1. valida el contrato       │
                    │ 2. split estratificado      │
                    │ 3. entrena TF-IDF + LogReg  │
                    │ 4. evalúa (F1 macro)        │
                    │ 5. quality gate             │
                    │ 6. registra + promueve      │
                    └──────────────┬──────────────┘
                                   │ HTTP
                                   ▼
          ┌──────────────── docker compose ────────────────┐
          │  MLflow server :5001  ──▶  Postgres (runs,     │
          │  (proxy de artefactos)     registry, aliases)  │
          │        │                                       │
          │        └──▶ volumen /mlartifacts               │
          └────────────────────────────────────────────────┘
```

## Inicio rápido

Requisitos: Python 3.11+ (`brew install python@3.12`), Docker Desktop y `make`.

```bash
make setup     # venv + dependencias + .env
make data      # descarga el dataset a data/raw (si no lo tienes ya)
make test      # tests unitarios (no necesitan Docker)
make up        # levanta Postgres + MLflow → http://localhost:5001
make train     # entrena, registra y promueve
make predict   # smoke test contra models:/support-intent@champion
```

`make help` lista todos los comandos.

## Fase 2a: serving con KServe

```
 MLflow Registry ──make serve-build──▶ imagen kind.local/support-intent-predictor:v<N>
   (@champion / vN)                         │  kind load
                                            ▼
 curl ─▶ port-forward ─▶ Istio ingress ─▶ Knative ─┬─▶ revisión vN-1 (estable, 80%)
                                                   └─▶ revisión vN   (canary, 20%)
```

Requisitos: `brew install kind kubectl` y Docker Desktop con al menos 8 GB de RAM.

```bash
make cluster-up                      # cluster kind "mlops"
make kserve-install                  # cert-manager + Istio + Knative + KServe v0.21 (~10 min)
make serve-deploy MODEL_REF=1        # v1 con el 100% del tráfico
make serve-predict MSG="where is my refund?"
make serve-canary MODEL_REF=2 PERCENT=20
make serve-traffic N=50              # cuenta respuestas por versión (≈40 / 10)
make serve-promote                   # o: make serve-rollback
make serve-status
```

### Decisiones de la Fase 2a

- **Una imagen inmutable por versión del modelo.** `serve-build` resuelve el alias en el
  registry, exporta el modelo y lo mete en la imagen `:v<N>`. El cluster no depende de
  que MLflow esté arriba para arrancar pods, y lo que corre en producción es exactamente
  lo que se probó. La alternativa (storage initializer descargando de S3 al arrancar)
  es la que usaremos en la nube.
- **Predictor custom con el SDK de KServe**, en lugar del runtime MLServer: control total
  de versiones (mismo scikit-learn/skops que en el entrenamiento), imagen nativa ARM64
  para Apple Silicon y una respuesta que incluye `model_version` para observar el canary.
- **Modo Knative** (no Standard): es el que soporta `canaryTrafficPercent` y escalado a
  cero. Promote y rollback son un `kubectl patch`, sin reconstruir nada.
- **`pandas<3` en el entrenamiento** porque KServe lo exige: el entorno de entrenamiento
  y el de serving deben ser compatibles para evitar sorpresas al cargar el modelo.

## Decisiones de diseño (Fase 1)

- **Aliases en lugar de stages.** MLflow dejó atrás los stages (`Staging`/`Production`).
  Aquí `champion` es lo que se sirve y `challenger` es una versión válida que no
  superó al champion. Hacer un rollback es mover el alias a otra versión, sin redeploy.
- **Quality gate antes de registrar.** Si el F1 macro queda por debajo de
  `quality_gate.min_f1_macro`, el modelo no llega al registry y el proceso
  sale con código 1. Así un pipeline de CI/CD se detiene solo.
- **Contrato de datos.** `data.validate` revisa columnas, nulos, textos vacíos y
  el mínimo de ejemplos por clase antes de gastar cómputo en entrenar.
- **Linaje.** Cada run guarda el SHA-256 del CSV, el dataset (`mlflow.log_input`),
  los hiperparámetros, las métricas, el classification report y la matriz de confusión.
- **El modelo recibe un DataFrame** con la columna `instruction` (gracias a un
  `ColumnTransformer`). Es el formato `dataframe_records` que usan MLflow serving
  y KServe, así que el mismo artefacto sirve en la Fase 2 sin cambios.
- **Los datos no van en git.** Se descargan con `make data`. Es reproducible y no
  hay dudas sobre redistribuir el dataset (licencia CDLA-Sharing-1.0).
- **Tests sin infraestructura.** Usan un dataset sintético con el mismo esquema y
  MLflow sobre SQLite, así que corren en GitHub Actions en segundos.

## Estructura

```
configs/train.yaml          hiperparámetros, quality gate, filtros de datos
infra/local/                docker compose + imagen del servidor MLflow
infra/k8s/                  config de kind + plantilla del InferenceService
serving/predictor/          predictor KServe (server.py) + Dockerfile
scripts/                    export del modelo + scripts de kind/KServe
src/support_intent/
  config.py                 YAML → dataclasses
  data.py                   carga, contrato de datos, split
  train.py                  entrenamiento + tracking + registro
  registry.py               promoción champion / challenger
  predict.py                smoke test contra el registry
tests/                      pytest (datos sintéticos)
.github/workflows/ci.yml    lint + tests + validación del compose
```
