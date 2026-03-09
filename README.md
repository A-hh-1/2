# AI 电商客服（FastAPI + LangChain + Vue3）

前后端分离项目骨架：

- `backend/`: Python + FastAPI，集成 LangChain（面向电商客服对话的最小可运行 API）
- `frontend/`: Vue3（Vite）前端目录与接口对接示例

## 目录结构（概要）

```
ai_customer_service/
  backend/
    app/
      main.py
      api/v1/
        api.py
        routes_chat.py
      core/
        config.py
      schemas/
        chat.py
      services/
        llm_chain.py
    requirements.txt
    .env.example
  frontend/
    README.md
    src/
      api/
        chat.ts
      components/
        ChatPanel.vue
      main.ts
      App.vue
```

## 后端（FastAPI）

1) 创建并激活虚拟环境（示例）：

```bash
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

2) 启动：

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

3) 打开 API 文档：

- Swagger: `http://localhost:8000/docs`

## 前端（Vue3）

前端建议用 Vite 初始化（更标准、依赖版本不会被骨架写死）。见 `frontend/README.md`。

## API 约定

- `POST /api/v1/chat`
  - 请求：`{ session_id?: string, message: string }`
  - 响应：`{ session_id: string, answer: string }`

