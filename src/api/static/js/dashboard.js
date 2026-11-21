/**
 * NODUS POC — Architecture-Aware Multi-Agent Refactoring Studio
 * Coordinates Cytoscape.js HTML Card Nodes, Dagre Layout, Explorer Tree,
 * Architectural Smells Cross-Highlighting, and Live Interactive AI Refactoring.
 */

// ============================================================================
// 1. Repository Catalog & Preset Code Snippets
// ============================================================================

const PRESETS = {
  "main-demo": {
    repo: "django/django",
    file: "src/main.py",
    smellCount: 3,
    // Original Smelly Code (Starts Unfixed)
    code: `@app.post("/api/v1/data")
def handle_data_request(req):
    user_input = req.json.get("payload")
    return process_data(user_input, flag=True)

def process_data(raw_payload, flag):
    # direct route dependency
    db = DatabaseConnector()
    clean_data = sanitize(raw_payload)
    return db.query(clean_data)

def sanitize(payload: str) -> CleanData:
    return CleanData(payload.strip().replace("'", ""))

class DatabaseConnector:
    # handles pool, auth, cache, sql
    def __init__(self):
        self.pool = ConnectionPool()
        self.auth = AuthTokenManager()
        self.cache = RedisCache()

    def query(self, user_input):
        cursor.execute("SELECT * WHERE id=" + str(user_input))
        return cursor.fetchall()`,

    // Refactored Implementation (Applied only when user clicks Refactor)
    refactoredCode: `class ConnectionManager:
    """Manages database connection pool lifecycles independently."""
    def __init__(self, pool_size=10):
        self.pool = ConnectionPool(size=pool_size)

class QueryExecutor:
    """Executes safe, parameterized database queries."""
    def __init__(self, conn_mgr: ConnectionManager):
        self.conn_mgr = conn_mgr

    def query(self, user_input: str):
        # Parameterized binding eliminates tainted dataflow risk (CWE-89)
        query = "SELECT * FROM data_records WHERE id = %s"
        return self.conn_mgr.pool.execute(query, (user_input,))

def sanitize(payload: str) -> CleanData:
    return CleanData(payload.strip().replace("'", ""))

class DataProcessingService:
    """Decoupled processing service with dependency injection."""
    def __init__(self, query_executor: QueryExecutor):
        self.executor = query_executor

    def process(self, raw_payload: str, flag: bool = True):
        clean_data = sanitize(raw_payload)
        return self.executor.query(clean_data)

@app.post("/api/v1/data")
def handle_data_request(req, service: DataProcessingService = Depends()):
    user_input = req.json.get("payload")
    return service.process(user_input)`,

    nodes: [
      {
        id: "node-api-route",
        type: "ROUTE",
        line: 14,
        title: "Route: /api/v1/data",
        code: `@app.post("/api/v1/data")\ndef handle_data_request(req):`,
        is_smelly: true,
        smell_prob: 0.88
      },
      {
        id: "node-process-data",
        type: "FUNCTION",
        line: 17,
        title: "Function: process_data",
        code: `def process_data(raw_payload, flag):\n    # direct route dependency`,
        is_smelly: true,
        smell_prob: 0.82
      },
      {
        id: "node-user-input",
        type: "VARIABLE",
        line: 20,
        title: "Variable: user_input",
        code: `user_input = req.json.get("payload")`,
        is_smelly: true,
        smell_prob: 0.94
      },
      {
        id: "node-validator",
        type: "VALIDATOR",
        line: 55,
        title: "Validator: sanitize()",
        code: `def sanitize(payload: str) -> CleanData:\n    return CleanData(...)`,
        is_smelly: false,
        smell_prob: 0.05
      },
      {
        id: "node-db-connector",
        type: "CLASS",
        line: 72,
        title: "Class: DatabaseConnector",
        code: `class DatabaseConnector:\n    # handles pool, auth, cache, sql`,
        is_smelly: true,
        smell_prob: 0.99
      },
      {
        id: "node-db-query",
        type: "DB CALL",
        line: 114,
        title: "DB Call: query()",
        code: `cursor.execute("SELECT * WHERE id=" + user_input)`,
        is_smelly: true,
        smell_prob: 0.96
      }
    ],
    edges: [
      { source: "node-api-route", target: "node-process-data", label: "Control Flow", type: "CFG" },
      { source: "node-api-route", target: "node-user-input", label: "Data Flow", type: "DFG" },
      { source: "node-user-input", target: "node-validator", label: "Data Flow", type: "DFG" },
      { source: "node-user-input", target: "node-process-data", label: "Tainted Data Flow", type: "TAINTED" },
      { source: "node-validator", target: "node-db-query", label: "Clean Data Flow", type: "CLEAN" },
      { source: "node-process-data", target: "node-db-connector", label: "Control Flow", type: "CFG" },
      { source: "node-db-connector", target: "node-db-query", label: "Control Flow", type: "CFG" }
    ],
    smells: [
      {
        id: "smell-1",
        title: "God Class Detected",
        severity: "High",
        description: "The DatabaseConnector class handles too many responsibilities (connection pooling, raw SQL query building, authentication, and caching).",
        nodes: ["node-db-connector"],
        patch: `class ConnectionManager:\n    def __init__(self, pool_size=10):\n        self.pool = ConnectionPool(size=pool_size)\n\nclass QueryExecutor:\n    def __init__(self, conn_mgr: ConnectionManager):\n        self.conn_mgr = conn_mgr\n\n    def query(self, user_input: str):\n        query = "SELECT * FROM data_records WHERE id = %s"\n        return self.conn_mgr.pool.execute(query, (user_input,))`,
        rationale: "Decomposed the monolithic DatabaseConnector into single-responsibility classes: ConnectionManager manages pool lifecycles, while QueryExecutor executes safe queries adhering to Single Responsibility Principle."
      },
      {
        id: "smell-2",
        title: "Tight Coupling",
        severity: "Medium",
        description: "process_data() is tightly coupled with external API routes without an abstraction layer or dependency injection.",
        nodes: ["node-process-data", "node-api-route"],
        patch: `class DataProcessingService:\n    def __init__(self, query_executor: QueryExecutor):\n        self.executor = query_executor\n\n    def process(self, raw_payload: str, flag: bool = True):\n        clean_data = sanitize(raw_payload)\n        return self.executor.query(clean_data)`,
        rationale: "Extracted domain logic into an injectable DataProcessingService. Route handlers now invoke service interfaces, decoupling web layer from database logic."
      },
      {
        id: "smell-3",
        title: "Insecure Data Flow",
        severity: "High",
        description: "Untrusted input flows directly into DB query without sanitization or parameterized bindings (CWE-89 SQLi risk).",
        nodes: ["node-user-input", "node-db-query"],
        patch: `def query_secure(user_id: int, query_executor: QueryExecutor):\n    # Bound SQL parameter to eliminate tainted input concatenation\n    query = "SELECT * FROM data_records WHERE id = %s"\n    return query_executor.execute_parameterized(query, (user_id,))`,
        rationale: "Replaced raw string concatenation with DB-API parameterized placeholders, severing the tainted dataflow edge directly at the database boundary."
      }
    ]
  },

  "god-class": {
    repo: "django/django",
    file: "src/user_manager.py",
    smellCount: 2,
    code: `class UserManager:
    def __init__(self, db_conn, email_service, sms_gateway, logger, auth_cache):
        self.db = db_conn
        self.email = email_service
        self.sms = sms_gateway
        self.logger = logger
        self.cache = auth_cache

    def create_user(self, username, email, phone, role):
        self.logger.info("Creating user: " + username)
        user_id = self.db.insert("users", {"name": username, "email": email, "phone": phone})
        self.cache.set("user:" + str(user_id), {"role": role})
        self.email.send(email, "Welcome to the Platform")
        self.sms.send(phone, "Your account is ready.")
        return user_id

    def delete_user(self, user_id):
        self.logger.warning("Deleting user: " + str(user_id))
        self.cache.delete("user:" + str(user_id))
        self.db.delete("users", user_id)
        return True`,

    refactoredCode: `class UserRepository:
    def __init__(self, db_conn):
        self.db = db_conn

    def insert_user(self, username, email, phone):
        return self.db.insert("users", {"name": username, "email": email, "phone": phone})

    def delete_user(self, user_id):
        return self.db.delete("users", user_id)


class NotificationService:
    def __init__(self, email_service, sms_gateway):
        self.email = email_service
        self.sms = sms_gateway

    def send_welcome_email(self, email):
        self.email.send(email, "Welcome to the Platform")

    def send_account_ready_sms(self, phone):
        self.sms.send(phone, "Your account is ready.")


class UserManager:
    def __init__(self, user_repo: UserRepository, notification_service: NotificationService, logger, auth_cache):
        self.user_repo = user_repo
        self.notification_service = notification_service
        self.logger = logger
        self.cache = auth_cache

    def create_user(self, username, email, phone, role):
        self.logger.info(f"Creating user: {username}")
        user_id = self.user_repo.insert_user(username, email, phone)
        self.cache.set(f"user:{user_id}", {"role": role})
        self.notification_service.send_welcome_email(email)
        self.notification_service.send_account_ready_sms(phone)
        return user_id

    def delete_user(self, user_id):
        self.logger.warning(f"Deleting user: {user_id}")
        self.cache.delete(f"user:{user_id}")
        self.user_repo.delete_user(user_id)
        return True`,

    nodes: [
      {
        id: "node-user-manager",
        type: "CLASS",
        line: 1,
        title: "Class: UserManager",
        code: `class UserManager:\n    def __init__(self, db_conn, email, sms, ...):`,
        is_smelly: true,
        smell_prob: 0.99
      },
      {
        id: "node-init-params",
        type: "FUNCTION",
        line: 2,
        title: "Method: __init__",
        code: `def __init__(self, db_conn, email_service, sms, logger, cache):`,
        is_smelly: true,
        smell_prob: 0.85
      },
      {
        id: "node-create-user",
        type: "FUNCTION",
        line: 9,
        title: "Method: create_user",
        code: `def create_user(self, username, email, phone, role):`,
        is_smelly: true,
        smell_prob: 0.92
      },
      {
        id: "node-db-insert",
        type: "DB CALL",
        line: 11,
        title: "DB Call: insert()",
        code: `user_id = self.db.insert("users", {"name": username, ...})`,
        is_smelly: false,
        smell_prob: 0.20
      },
      {
        id: "node-delete-user",
        type: "FUNCTION",
        line: 17,
        title: "Method: delete_user",
        code: `def delete_user(self, user_id):`,
        is_smelly: true,
        smell_prob: 0.88
      }
    ],
    edges: [
      { source: "node-user-manager", target: "node-init-params", label: "AST Parent", type: "CFG" },
      { source: "node-user-manager", target: "node-create-user", label: "Control Flow", type: "CFG" },
      { source: "node-create-user", target: "node-db-insert", label: "Data Flow", type: "DFG" },
      { source: "node-user-manager", target: "node-delete-user", label: "Control Flow", type: "CFG" }
    ],
    smells: [
      {
        id: "smell-gc-1",
        title: "God Class / Bloated Responsibilities",
        severity: "High",
        description: "UserManager accumulates multiple disparate domains: database persistence, SMS notifications, email dispatch, caching, and logging.",
        nodes: ["node-user-manager", "node-delete-user"],
        patch: `class UserRepository:\n    def __init__(self, db_conn):\n        self.db = db_conn\n    def insert_user(self, username, email, phone):\n        return self.db.insert("users", {"name": username, "email": email, "phone": phone})\n    def delete_user(self, user_id):\n        return self.db.delete("users", user_id)\n\nclass NotificationService:\n    def __init__(self, email_service, sms_gateway):\n        self.email, self.sms = email_service, sms_gateway\n    def send_welcome_email(self, email):\n        self.email.send(email, "Welcome")\n    def send_account_ready_sms(self, phone):\n        self.sms.send(phone, "Your account is ready.")`,
        rationale: "Segregated persistence into UserRepository and notifications into NotificationService. UserManager now coordinates high-level business workflow using Dependency Injection."
      },
      {
        id: "smell-gc-2",
        title: "Long Parameter List",
        severity: "Medium",
        description: "__init__ takes 5 discrete infrastructure services and create_user takes 4 primitive parameters.",
        nodes: ["node-init-params", "node-create-user"],
        patch: `@dataclass\nclass UserRegistrationDto:\n    username: str\n    email: str\n    phone: str\n    role: str = "member"`,
        rationale: "Encapsulated user registration fields into a cohesive Data Transfer Object (DTO) and injected service dependencies."
      }
    ]
  },

  "long-params": {
    repo: "django/django",
    file: "src/data_processor.py",
    smellCount: 2,
    code: `def process_data(data, flag1, flag2, flag3, mode, opt1, opt2, opt3, thresh, max_iter, debug):
    results = []
    for item in data:
        if flag1:
            if flag2:
                if flag3:
                    if mode == 1:
                        results.append(item * 2)
                    elif mode == 2:
                        results.append(item + 10)
    return results`,

    refactoredCode: `@dataclass
class ProcessingConfig:
    mode: int = 1
    flag1: bool = True
    flag2: bool = True
    flag3: bool = True

def process_data(data: list, config: ProcessingConfig) -> list:
    # Early guard clause eliminates arrow anti-pattern
    if not (config.flag1 and config.flag2 and config.flag3):
        return []

    transforms = {
        1: lambda x: x * 2,
        2: lambda x: x + 10
    }
    transform = transforms.get(config.mode, lambda x: x)
    return [transform(item) for item in data]`,

    nodes: [
      {
        id: "node-proc-fn",
        type: "FUNCTION",
        line: 1,
        title: "Function: process_data",
        code: `def process_data(data, flag1, flag2, ...):`,
        is_smelly: true,
        smell_prob: 0.98
      },
      {
        id: "node-nest-1",
        type: "CONTROL_FLOW",
        line: 4,
        title: "Conditional: if flag1",
        code: `if flag1: if flag2: if flag3:`,
        is_smelly: true,
        smell_prob: 0.92
      },
      {
        id: "node-ret",
        type: "RETURN",
        line: 11,
        title: "Return: results",
        code: `return results`,
        is_smelly: false,
        smell_prob: 0.05
      }
    ],
    edges: [
      { source: "node-proc-fn", target: "node-nest-1", label: "Control Flow", type: "CFG" },
      { source: "node-nest-1", target: "node-ret", label: "Control Flow", type: "CFG" }
    ],
    smells: [
      {
        id: "smell-lp-1",
        title: "Long Parameter List (11 Parameters)",
        severity: "High",
        description: "Function accepts 11 discrete parameters, including dead flags (opt1, opt2, opt3, max_iter, debug).",
        nodes: ["node-proc-fn"],
        patch: `@dataclass\nclass ProcessingConfig:\n    mode: int = 1\n    flag1: bool = True\n    flag2: bool = True\n    flag3: bool = True`,
        rationale: "Consolidated parameter list into a typed configuration object and eliminated unused flags."
      },
      {
        id: "smell-lp-2",
        title: "Deeply Nested Conditionals (Arrow Anti-Pattern)",
        severity: "High",
        description: "Four levels of nested `if` statements impair cyclomatic complexity and readability.",
        nodes: ["node-nest-1"],
        patch: `def process_data_flat(data, config: ProcessingConfig):\n    if not (config.flag1 and config.flag2 and config.flag3): return []\n    factor = 2 if config.mode == 1 else 10\n    return [item * factor for item in data]`,
        rationale: "Flattened nesting using guard clauses and dictionary-based dispatch."
      }
    ]
  },

  "routes-demo": {
    repo: "django/django",
    file: "api/routes.py",
    smellCount: 1,
    code: `@router.get("/api/v1/users/{user_id}")
def get_user_profile(user_id: int):
    # Tight coupling with raw connection without service abstraction
    db = DatabaseConnector()
    user = db.query(f"SELECT * FROM users WHERE id={user_id}")
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"status": "success", "data": user}`,

    refactoredCode: `@router.get("/api/v1/users/{user_id}")
def get_user_profile(user_id: int, user_service: UserService = Depends()):
    # Injected domain service decouples HTTP controller from database queries
    user = user_service.get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"status": "success", "data": user}`,

    nodes: [
      {
        id: "node-route-get",
        type: "ROUTE",
        line: 1,
        title: "Route: /api/v1/users",
        code: `@router.get("/api/v1/users/{user_id}")`,
        is_smelly: true,
        smell_prob: 0.89
      },
      {
        id: "node-route-query",
        type: "DB CALL",
        line: 5,
        title: "DB Call: query()",
        code: `db.query(f"SELECT * FROM users...")`,
        is_smelly: true,
        smell_prob: 0.95
      }
    ],
    edges: [
      { source: "node-route-get", target: "node-route-query", label: "Tainted Data Flow", type: "TAINTED" }
    ],
    smells: [
      {
        id: "smell-rt-1",
        title: "Feature Envy / Route Coupling",
        severity: "Medium",
        description: "API route controller directly executes raw SQL without service or repository abstraction layer.",
        nodes: ["node-route-get", "node-route-query"],
        patch: `@router.get("/api/v1/users/{user_id}")\ndef get_user_profile(user_id: int, user_service: UserService = Depends()):\n    user = user_service.get_user_by_id(user_id)\n    if not user: raise HTTPException(status_code=404)\n    return {"status": "success", "data": user}`,
        rationale: "Injected UserService dependency to decouple HTTP presentation layer from database querying."
      }
    ]
  },

  "database-demo": {
    repo: "django/django",
    file: "models/database.py",
    smellCount: 1,
    code: `class DatabaseConnector:
    def __init__(self, host, port, user, password):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.pool = []
        self.cache = {}
        self.auth_token = None

    def query(self, raw_sql):
        # Raw SQL execution
        return {"rows": []}`,

    refactoredCode: `class ConnectionPool:\n    def __init__(self, host, port, user, password):\n        self.host, self.port = host, port\n\nclass CacheStorage:\n    def __init__(self):\n        self.cache = {}\n\nclass QueryExecutor:\n    def __init__(self, pool: ConnectionPool):\n        self.pool = pool\n    def query(self, query: str, params: tuple):\n        return {"rows": []}`,

    nodes: [
      {
        id: "node-db-model",
        type: "CLASS",
        line: 1,
        title: "Class: DatabaseConnector",
        code: `class DatabaseConnector:\n    def __init__(self, host, port, ...):`,
        is_smelly: true,
        smell_prob: 0.96
      }
    ],
    edges: [],
    smells: [
      {
        id: "smell-db-1",
        title: "God Class / Monolithic Model",
        severity: "High",
        description: "DatabaseConnector couples connection pooling, caching, and authentication into one class.",
        nodes: ["node-db-model"],
        patch: `class ConnectionPool:\n    def __init__(self, host, port): ...\n\nclass CacheStorage:\n    def __init__(self): ...\n\nclass QueryExecutor:\n    def __init__(self, pool: ConnectionPool): ...`,
        rationale: "Separated concerns into dedicated classes adhering to Single Responsibility Principle."
      }
    ]
  },

  "clean-sample": {
    repo: "django/django",
    file: "utils/geometry_calculator.py",
    smellCount: 0,
    code: `class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def distance_to(self, other: "Point") -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        return (dx ** 2 + dy ** 2) ** 0.5`,
    refactoredCode: `class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def distance_to(self, other: "Point") -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        return (dx ** 2 + dy ** 2) ** 0.5`,
    nodes: [
      {
        id: "node-point-class",
        type: "CLASS",
        line: 1,
        title: "Class: Point",
        code: `class Point:\n    def __init__(self, x: float, y: float):`,
        is_smelly: false,
        smell_prob: 0.02
      },
      {
        id: "node-dist-method",
        type: "FUNCTION",
        line: 6,
        title: "Method: distance_to",
        code: `def distance_to(self, other: "Point") -> float:`,
        is_smelly: false,
        smell_prob: 0.01
      }
    ],
    edges: [
      { source: "node-point-class", target: "node-dist-method", label: "AST Member", type: "CFG" }
    ],
    smells: []
  }
};

let cy = null;
let currentPresetKey = "main-demo";
let activeRefactoredSmellIds = new Set();
let currentEditorMode = "original"; // "original" | "refactored"

// ============================================================================
// 2. View Management & Landing Ingestion Logic
// ============================================================================

function showLandingView() {
  const landing = document.getElementById("landing-page");
  const studio = document.getElementById("studio-layout");
  const btnHeader = document.getElementById("btn-header-new-upload");
  if (landing) landing.style.display = "block";
  if (studio) studio.style.display = "none";
  if (btnHeader) btnHeader.style.display = "none";
}

function showStudioView() {
  const landing = document.getElementById("landing-page");
  const studio = document.getElementById("studio-layout");
  const btnHeader = document.getElementById("btn-header-new-upload");
  if (landing) landing.style.display = "none";
  if (studio) studio.style.display = "grid";
  if (btnHeader) btnHeader.style.display = "inline-flex";

  setTimeout(() => {
    if (cy) {
      cy.resize();
      cy.fit(undefined, 35);
    }
  }, 120);
}

function initLandingPage() {
  // 1. Tab toggling
  const tabPaste = document.getElementById("tab-paste-code");
  const tabUpload = document.getElementById("tab-upload-file");
  const panePaste = document.getElementById("pane-paste-code");
  const paneUpload = document.getElementById("pane-upload-file");

  if (tabPaste && tabUpload) {
    tabPaste.addEventListener("click", () => {
      tabPaste.classList.add("active");
      tabUpload.classList.remove("active");
      if (panePaste) panePaste.style.display = "block";
      if (paneUpload) paneUpload.style.display = "none";
    });

    tabUpload.addEventListener("click", () => {
      tabUpload.classList.add("active");
      tabPaste.classList.remove("active");
      if (paneUpload) paneUpload.style.display = "block";
      if (panePaste) panePaste.style.display = "none";
    });
  }

  // 2. Sample Snippets
  const btnSampleGod = document.getElementById("btn-sample-god-class");
  const btnSampleParam = document.getElementById("btn-sample-long-param");
  const btnSampleEnvy = document.getElementById("btn-sample-feature-envy");
  const btnClear = document.getElementById("btn-clear-code");
  const codeTextarea = document.getElementById("landing-code-textarea");
  const filenameInput = document.getElementById("landing-filename-input");

  if (btnSampleGod) {
    btnSampleGod.addEventListener("click", () => {
      if (codeTextarea) codeTextarea.value = PRESETS["main-demo"] ? PRESETS["main-demo"].code : "";
      if (filenameInput) filenameInput.value = "user_manager.py";
      showToast("Sample Loaded", "Loaded God Class benchmark (user_manager.py)", "info");
    });
  }

  if (btnSampleParam) {
    btnSampleParam.addEventListener("click", () => {
      if (codeTextarea) codeTextarea.value = PRESETS["payment-gateway"] ? PRESETS["payment-gateway"].code : "";
      if (filenameInput) filenameInput.value = "payment_gateway.py";
      showToast("Sample Loaded", "Loaded Long Parameter List benchmark (payment_gateway.py)", "info");
    });
  }

  if (btnSampleEnvy) {
    btnSampleEnvy.addEventListener("click", () => {
      if (codeTextarea) codeTextarea.value = PRESETS["order-service"] ? PRESETS["order-service"].code : "";
      if (filenameInput) filenameInput.value = "order_service.py";
      showToast("Sample Loaded", "Loaded Feature Envy benchmark (order_service.py)", "info");
    });
  }

  if (btnClear) {
    btnClear.addEventListener("click", () => {
      if (codeTextarea) codeTextarea.value = "";
      if (filenameInput) filenameInput.value = "main.py";
      removeSelectedFile();
    });
  }

  // 3. File Upload & Drag-and-Drop
  const fileInput = document.getElementById("landing-file-input");
  const dropzone = document.getElementById("landing-dropzone");
  const btnBrowse = document.getElementById("btn-browse-file");
  const btnRemoveFile = document.getElementById("btn-remove-uploaded-file");

  if (btnBrowse && fileInput) {
    btnBrowse.addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
  }

  if (fileInput) {
    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (file) handleUploadedFile(file);
    });
  }

  if (dropzone) {
    dropzone.addEventListener("click", () => {
      if (fileInput) fileInput.click();
    });

    ["dragenter", "dragover"].forEach(evtName => {
      dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach(evtName => {
      dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
      const dt = e.dataTransfer;
      if (dt && dt.files && dt.files[0]) {
        handleUploadedFile(dt.files[0]);
      }
    });
  }

  if (btnRemoveFile) {
    btnRemoveFile.addEventListener("click", (e) => {
      e.stopPropagation();
      removeSelectedFile();
    });
  }

  // 4. Launch Analysis Button
  const btnLaunch = document.getElementById("btn-launch-analysis");
  if (btnLaunch) {
    btnLaunch.addEventListener("click", async () => {
      const code = (codeTextarea ? codeTextarea.value : "").trim();
      const filename = (filenameInput ? filenameInput.value : "").trim() || "main.py";

      if (!code) {
        showToast("Code Required", "Please paste Python code or upload a .py file before running analysis.", "error");
        return;
      }

      btnLaunch.disabled = true;
      const origHtml = btnLaunch.innerHTML;
      btnLaunch.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Extracting CPG & Detecting Flaws...`;

      try {
        await analyzeCustomSourceCode(code, filename);
      } finally {
        btnLaunch.disabled = false;
        btnLaunch.innerHTML = origHtml;
      }
    });
  }

  // 5. Benchmark cards on landing page
  document.querySelectorAll(".landing-benchmarks .benchmark-card").forEach(card => {
    card.addEventListener("click", () => {
      const presetKey = card.dataset.preset;
      if (presetKey && PRESETS[presetKey]) {
        showStudioView();
        loadPreset(presetKey);
      }
    });
  });

  // 6. Header return button to landing view
  const btnHeaderUpload = document.getElementById("btn-header-new-upload");
  if (btnHeaderUpload) {
    btnHeaderUpload.addEventListener("click", () => {
      showLandingView();
    });
  }

  const btnSwitchRepo = document.getElementById("btn-switch-repo");
  if (btnSwitchRepo) {
    btnSwitchRepo.addEventListener("click", () => {
      showLandingView();
    });
  }
}

function handleUploadedFile(file) {
  if (!file) return;

  const previewBox = document.getElementById("dropzone-file-preview");
  const contentBox = document.getElementById("dropzone-content");
  const previewName = document.getElementById("preview-filename");
  const previewSize = document.getElementById("preview-filesize");
  const filenameInput = document.getElementById("landing-filename-input");
  const codeTextarea = document.getElementById("landing-code-textarea");

  const sizeKb = (file.size / 1024).toFixed(1);
  if (previewName) previewName.innerText = file.name;
  if (previewSize) previewSize.innerText = `${sizeKb} KB`;
  if (filenameInput) filenameInput.value = file.name;

  if (previewBox) previewBox.style.display = "block";
  if (contentBox) contentBox.style.display = "none";

  const reader = new FileReader();
  reader.onload = (e) => {
    const text = e.target.result;
    if (codeTextarea) codeTextarea.value = text;
    showToast("File Loaded", `Ready to analyze ${file.name} (${sizeKb} KB)`, "success");
  };
  reader.onerror = () => {
    showToast("Read Error", "Failed to read the selected file.", "error");
  };
  reader.readAsText(file);
}

function removeSelectedFile() {
  const fileInput = document.getElementById("landing-file-input");
  const previewBox = document.getElementById("dropzone-file-preview");
  const contentBox = document.getElementById("dropzone-content");
  const codeTextarea = document.getElementById("landing-code-textarea");
  const filenameInput = document.getElementById("landing-filename-input");

  if (fileInput) fileInput.value = "";
  if (previewBox) previewBox.style.display = "none";
  if (contentBox) contentBox.style.display = "block";
  if (codeTextarea) codeTextarea.value = "";
  if (filenameInput) filenameInput.value = "main.py";
}

async function analyzeCustomSourceCode(code, filename) {
  if (!code || !code.trim()) {
    showToast("Input Required", "Please paste Python source code or select a .py file to analyze.", "error");
    return;
  }

  const cleanName = filename || "custom_snippet.py";

  // Switch UI view to studio
  showStudioView();

  // Update labels
  document.getElementById("current-repo-label").innerText = "user_workspace";
  document.getElementById("current-file-label").innerText = cleanName;

  // Set editor code
  const editor = document.getElementById("source-code-editor");
  if (editor) editor.value = code;

  // Clear previous smells & refactored states
  activeRefactoredSmellIds.clear();
  setEditorMode("original");

  // Show loading indicator on graph and smells panel
  const smellContainer = document.getElementById("smell-cards-container");
  if (smellContainer) {
    smellContainer.innerHTML = `
      <div style="padding: 30px; text-align: center; color: var(--text-muted);">
        <i class="fa-solid fa-spinner fa-spin fa-2x text-orange" style="margin-bottom: 12px;"></i>
        <h4 style="color: var(--text-main); margin-bottom: 4px;">Analyzing CPG with Nodus GNN...</h4>
        <p style="font-size: 12px;">Extracting AST/CFG & calculating architectural smell probabilities...</p>
      </div>
    `;
  }

  showToast("Analysis Initiated", `Parsing Code Property Graph for ${cleanName}...`, "info");

  try {
    const res = await fetch("/analyze-and-refactor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file_name: cleanName,
        source_code: code,
        invoke_llm: false,
        k_hop: 2,
        format: "yaml"
      })
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server returned HTTP ${res.status}`);
    }

    const data = await res.json();

    // 1. Ingest Nodes and Edges into Cytoscape
    let gNodes = [];
    if (data.compressed_graph_nodes && data.compressed_graph_nodes.length > 0) {
      gNodes = data.compressed_graph_nodes.map(n => ({
        id: `node-${n.id}`,
        type: n.type || "AST_NODE",
        line: n.line || 1,
        title: `${n.type || 'Node'}: ${n.name || n.id}`,
        code: n.code || "--",
        is_smelly: n.is_flagged_smell || false,
        smell_prob: n.is_flagged_smell ? 0.92 : 0.05
      }));
    } else {
      gNodes = [
        { id: "node-root", type: "MODULE", line: 1, title: `Module: ${cleanName}`, code: code.split("\n")[0] || "# module", is_smelly: false }
      ];
    }

    let gEdges = [];
    if (data.compressed_graph_edges && data.compressed_graph_edges.length > 0) {
      gEdges = data.compressed_graph_edges.map(e => ({
        source: `node-${e.source}`,
        target: `node-${e.target}`,
        label: e.relation || "AST"
      }));
    }

    renderGraphElements(gNodes, gEdges);

    // 2. Ingest Smells into UI
    const detectedSmells = [];
    const flaggedNodes = data.flagged_smelly_nodes || [];

    if (flaggedNodes.length > 0) {
      const godClassNodes = flaggedNodes.filter(n => n.label === "TYPE_DECL" || n.smell_probability >= 0.90);
      const methodNodes = flaggedNodes.filter(n => n.label === "METHOD" || (n.smell_probability >= 0.80 && n.label !== "TYPE_DECL"));
      const otherNodes = flaggedNodes.filter(n => !godClassNodes.includes(n) && !methodNodes.includes(n));

      if (godClassNodes.length > 0) {
        detectedSmells.push({
          id: "smell-god-class",
          title: "God Class / High Coupling",
          severity: "Critical",
          description: `Disproportionately large structural component with excessive coupling (${godClassNodes.length} critical anchors). Violates Single Responsibility Principle.`,
          nodes: godClassNodes.map(n => `node-${n.node_id}`),
          affectedLines: godClassNodes.map(n => n.line),
          rationale: "Decompose into dedicated cohesive SRP classes with separated persistence and communication boundaries."
        });
      }

      if (methodNodes.length > 0) {
        detectedSmells.push({
          id: "smell-long-method",
          title: "Complex Method / High Cyclomatic Complexity",
          severity: "High",
          description: `Methods exceed cyclomatic complexity and structural branching threshold. Impairs testability and error isolation.`,
          nodes: methodNodes.map(n => `node-${n.node_id}`),
          affectedLines: methodNodes.map(n => n.line),
          rationale: "Extract sub-methods, flatten nesting with guard clauses, and introduce typed configuration objects."
        });
      }

      if (otherNodes.length > 0 && detectedSmells.length < 3) {
        detectedSmells.push({
          id: "smell-structural-flaw",
          title: "Structural Dependency Flaws",
          severity: "Medium",
          description: `${otherNodes.length} secondary structural components flagged with anomalous fan-in/fan-out patterns.`,
          nodes: otherNodes.slice(0, 6).map(n => `node-${n.node_id}`),
          affectedLines: otherNodes.slice(0, 6).map(n => n.line),
          rationale: "Refactor control flow and decouple shared mutable references."
        });
      }
    }

    // Save custom preset dynamically into PRESETS so refactoring & reverting works seamlessly
    PRESETS["custom-upload"] = {
      file: cleanName,
      repo: "user_workspace",
      code: code,
      refactoredCode: null,
      nodes: gNodes,
      edges: gEdges,
      smells: detectedSmells
    };
    currentPresetKey = "custom-upload";

    // 3. Render Smells List
    renderSmellCards(detectedSmells);
    updateSmellHeaderCount();

    // 4. Update YAML Context
    document.getElementById("yaml-code-output").innerText = data.compressed_graph_context || "# Context compressed.";

    showToast(
      "CPG Extraction Complete",
      `Constructed CPG with ${data.total_nodes} nodes and identified ${detectedSmells.length} smell cluster(s) in ${data.execution_time_seconds}s.`,
      "success"
    );

  } catch (err) {
    console.error("Failed to analyze code:", err);
    showToast("Analysis Error", `Could not analyze code: ${err.message}`, "error");
  }
}

// ============================================================================
// 3. DOM Initialization
// ============================================================================

document.addEventListener("DOMContentLoaded", () => {
  initCytoscape();
  initLandingPage();
  initEventListeners();
  showLandingView();
});

// ============================================================================
// 3. Cytoscape Graph Engine Initialization
// ============================================================================

function initCytoscape() {
  const container = document.getElementById("cy-graph");
  if (!container) return;

  cy = cytoscape({
    container: container,
    elements: [],
    style: [
      // Base Node (Invisible boundary box so HTML card renders smoothly)
      {
        selector: "node",
        style: {
          "width": 240,
          "height": 135,
          "shape": "roundrectangle",
          "background-opacity": 0,
          "border-width": 0,
          "border-opacity": 0
        }
      },
      // Edge Styles matching POC legend
      {
        selector: "edge",
        style: {
          "width": 2.2,
          "curve-style": "bezier",
          "target-arrow-shape": "triangle",
          "arrow-scale": 1.1,
          "font-family": "Inter, sans-serif",
          "font-size": 10,
          "font-weight": 600,
          "text-rotation": "autorotate",
          "text-background-opacity": 0.9,
          "text-background-color": "#ffffff",
          "text-background-padding": 3,
          "text-background-shape": "roundrectangle"
        }
      },
      // CFG: Solid Blue
      {
        selector: "edge[type='CFG']",
        style: {
          "line-color": "#2563eb",
          "target-arrow-color": "#2563eb",
          "label": "data(label)",
          "color": "#1d4ed8"
        }
      },
      // DFG: Dashed Cyan
      {
        selector: "edge[type='DFG']",
        style: {
          "line-color": "#0284c7",
          "target-arrow-color": "#0284c7",
          "line-style": "dashed",
          "label": "data(label)",
          "color": "#0369a1"
        }
      },
      // Tainted: Dashed Red
      {
        selector: "edge[type='TAINTED']",
        style: {
          "line-color": "#ef4444",
          "target-arrow-color": "#ef4444",
          "line-style": "dashed",
          "label": "data(label)",
          "color": "#b91c1c"
        }
      },
      // Clean: Dashed Green
      {
        selector: "edge[type='CLEAN']",
        style: {
          "line-color": "#10b981",
          "target-arrow-color": "#10b981",
          "line-style": "dashed",
          "label": "data(label)",
          "color": "#15803d"
        }
      }
    ],
    layout: {
      name: "dagre",
      rankDir: "LR",
      nodeSep: 60,
      rankSep: 110,
      animate: false
    },
    wheelSensitivity: 0.25,
    minZoom: 0.3,
    maxZoom: 2.5
  });

  // Enable HTML card node rendering
  if (cy.nodeHtmlLabel) {
    cy.nodeHtmlLabel([
      {
        query: "node",
        valign: "center",
        halign: "center",
        valignBox: "center",
        halignBox: "center",
        tpl: function(data) {
          const isRefactored = data.is_refactored;
          const isSmelly = data.is_smelly && !isRefactored;
          const badgeClass = getBadgeClass(data.type);
          const icon = getTypeIcon(data.type);

          let statusClass = "";
          if (isRefactored) statusClass = "refactored";
          else if (isSmelly) statusClass = "smelly";

          return `
            <div class="cpg-card-node ${statusClass}" id="card-${data.id}" data-id="${data.id}">
              <div class="cpg-card-header">
                <span class="cpg-badge ${badgeClass}">
                  ${icon} ${data.type || 'NODE'}
                </span>
                <span class="cpg-line">${isRefactored ? '<i class="fa-solid fa-check text-green"></i> ' : ''}L${data.line || 1}</span>
              </div>
              <div class="cpg-card-title" title="${escapeHtml(data.title || '')}">${escapeHtml(data.title || data.id)}</div>
              <div class="cpg-card-code">
                <code>${escapeHtml(data.code || '--')}</code>
              </div>
            </div>
          `;
        }
      }
    ]);
  }

  // Node Click Handlers
  cy.on("tap", "node", (evt) => {
    const node = evt.target;
    const nodeId = node.id();
    highlightNode(nodeId);
  });
}

function getBadgeClass(type) {
  const t = (type || "").toUpperCase();
  if (t.includes("ROUTE")) return "badge-route";
  if (t.includes("FUNCTION") || t.includes("METHOD")) return "badge-function";
  if (t.includes("VARIABLE") || t.includes("IDENTIFIER")) return "badge-variable";
  if (t.includes("VALIDATOR")) return "badge-validator";
  if (t.includes("CLASS") || t.includes("TYPE_DECL")) return "badge-class";
  if (t.includes("DB") || t.includes("CALL")) return "badge-db";
  if (t.includes("PARAM")) return "badge-param";
  return "badge-default";
}

function getTypeIcon(type) {
  const t = (type || "").toUpperCase();
  if (t.includes("ROUTE")) return `<i class="fa-solid fa-route"></i>`;
  if (t.includes("FUNCTION") || t.includes("METHOD")) return `<i class="fa-solid fa-code"></i>`;
  if (t.includes("VARIABLE")) return `<i class="fa-solid fa-xmark"></i>`;
  if (t.includes("VALIDATOR")) return `<i class="fa-solid fa-shield-halved"></i>`;
  if (t.includes("CLASS") || t.includes("TYPE_DECL")) return `<i class="fa-solid fa-building-columns"></i>`;
  if (t.includes("DB") || t.includes("CALL")) return `<i class="fa-solid fa-database"></i>`;
  if (t.includes("PARAM")) return `<i class="fa-solid fa-sliders"></i>`;
  return `<i class="fa-solid fa-cube"></i>`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// ============================================================================
// 4. Preset & File Tree Loader (Starts with SMELLS UNFIXED)
// ============================================================================

function loadPreset(presetKey) {
  const preset = PRESETS[presetKey];
  if (!preset) return;

  showStudioView();
  currentPresetKey = presetKey;
  // Reset refactored state: smells start UNFIXED
  activeRefactoredSmellIds.clear();
  setEditorMode("original");

  // 1. Update Header Breadcrumbs
  document.getElementById("current-repo-label").innerText = preset.repo;
  document.getElementById("current-file-label").innerText = preset.file;

  // 2. Update File Tree Active State
  document.querySelectorAll(".tree-item").forEach(item => {
    item.classList.toggle("active", item.dataset.preset === presetKey);
  });

  // 3. Update Right Panel Smells Header
  updateSmellHeaderCount();

  // 4. Render Architectural Smell Cards on Right Panel
  renderSmellCards(preset.smells || []);

  // 5. Render CPG Canvas Elements (Original Smelly State)
  renderGraphElements(preset.nodes || [], preset.edges || []);
}

function updateSmellHeaderCount() {
  const preset = PRESETS[currentPresetKey];
  if (!preset) return;

  const totalSmells = (preset.smells || []).length;
  const remainingSmells = (preset.smells || []).filter(s => !activeRefactoredSmellIds.has(s.id)).length;
  const countBadge = document.getElementById("header-smell-count");

  if (!countBadge) return;

  if (totalSmells === 0 || remainingSmells === 0) {
    countBadge.innerText = totalSmells === 0 ? "0 Smells" : "0 Remaining (Clean Architecture)";
    countBadge.className = "badge-smell-header badge-clean";
  } else {
    countBadge.innerText = `${remainingSmells} Detected`;
    countBadge.className = "badge-smell-header";
  }
}

function renderSmellCards(smells) {
  const container = document.getElementById("smell-cards-container");
  if (!container) return;

  if (smells.length === 0) {
    container.innerHTML = `
      <div class="smell-card" style="border-color: #bbf7d0; background-color: #f0fdf4;">
        <div class="smell-card-header">
          <div class="smell-card-title-group" style="color: #15803d;">
            <i class="fa-solid fa-circle-check"></i> Clean Architecture
          </div>
          <span class="severity-pill" style="background-color: #dcfce7; color: #16a34a;">0 Smells</span>
        </div>
        <p class="smell-description" style="color: #166534;">
          The module conforms to clean structural patterns. No architectural debt detected.
        </p>
      </div>
    `;
    return;
  }

  container.innerHTML = smells.map(smell => {
    const isResolved = activeRefactoredSmellIds.has(smell.id);
    const isHigh = (smell.severity || "").toLowerCase() === "high";
    const sevClass = isResolved ? "sev-resolved" : (isHigh ? "sev-high" : "sev-medium");
    const iconClass = isResolved ? "fa-circle-check text-green" : (isHigh ? "fa-triangle-exclamation smell-icon-high" : "fa-triangle-exclamation smell-icon-medium");

    const nodeChipsHtml = (smell.nodes || []).map(nid => `
      <span class="node-chip" data-node-id="${nid}" onclick="highlightNode('${nid}')">${nid}</span>
    `).join("");

    return `
      <div class="smell-card ${isResolved ? 'resolved' : (isHigh ? 'severity-high' : '')}" id="${smell.id}">
        <div class="smell-card-header">
          <div class="smell-card-title-group">
            <i class="fa-solid ${iconClass}"></i>
            <span>${escapeHtml(smell.title)}</span>
          </div>
          <span class="severity-pill ${sevClass}">
            ${isResolved ? '<i class="fa-solid fa-check"></i> Refactored' : escapeHtml(smell.severity)}
          </span>
        </div>

        <p class="smell-description">
          ${escapeHtml(smell.description)}
        </p>

        <div class="smell-nodes-row">
          <span>Nodes:</span>
          ${nodeChipsHtml}
        </div>

        <div class="smell-action-row">
          <span class="btn-focus-hint" onclick="focusNodes(${JSON.stringify(smell.nodes).replace(/"/g, '&quot;')})">
            ${isResolved ? 'Focus Refactored Nodes' : 'Click to focus'}
          </span>
          
          <div style="display: flex; gap: 6px; align-items: center;">
            ${isResolved ? `
              <button class="btn-revert-smell" onclick="revertRefactorSmell('${smell.id}')" title="Revert this refactoring">
                <i class="fa-solid fa-rotate-left"></i> Revert
              </button>
              <button class="btn-view-patch" onclick="openRefactorModal('${smell.id}')">
                <i class="fa-solid fa-code-compare"></i> View Patch
              </button>
            ` : `
              <button class="btn-auto-refactor" onclick="executeRefactorSmell('${smell.id}')">
                <i class="fa-solid fa-wand-magic-sparkles"></i> Auto-Refactor (AI)
              </button>
            `}
          </div>
        </div>
      </div>
    `;
  }).join("");
}

function renderGraphElements(nodes, edges) {
  if (!cy) return;

  const elements = [];

  // Add Nodes with current refactored state
  nodes.forEach(n => {
    // Check if any smell containing this node has been resolved
    const isSmellResolved = Array.from(activeRefactoredSmellIds).some(smellId => {
      const preset = PRESETS[currentPresetKey];
      const sm = (preset.smells || []).find(s => s.id === smellId);
      return sm && (sm.nodes || []).includes(n.id);
    });

    const isRefactored = isSmellResolved;
    const isSmelly = n.is_smelly && !isRefactored;

    elements.push({
      group: "nodes",
      data: {
        id: n.id,
        type: n.type,
        line: n.line,
        title: n.title,
        code: n.code,
        is_smelly: isSmelly,
        is_refactored: isRefactored,
        smell_prob: n.smell_prob
      }
    });
  });

  // Add Edges
  const validNodeIds = new Set(nodes.map(n => n.id));
  edges.forEach((e, idx) => {
    if (!validNodeIds.has(e.source) || !validNodeIds.has(e.target)) return;
    // If connected nodes are refactored, edge becomes clean
    let edgeType = e.type || "CFG";
    let edgeLabel = e.label || "";

    const isSrcRefactored = Array.from(activeRefactoredSmellIds).some(smellId => {
      const preset = PRESETS[currentPresetKey];
      const sm = (preset.smells || []).find(s => s.id === smellId);
      return sm && (sm.nodes || []).includes(e.source);
    });

    const isTgtRefactored = Array.from(activeRefactoredSmellIds).some(smellId => {
      const preset = PRESETS[currentPresetKey];
      const sm = (preset.smells || []).find(s => s.id === smellId);
      return sm && (sm.nodes || []).includes(e.target);
    });

    if (edgeType === "TAINTED" && (isSrcRefactored || isTgtRefactored)) {
      edgeType = "CLEAN";
      edgeLabel = "Clean Data Flow";
    }

    elements.push({
      group: "edges",
      data: {
        id: `e-${idx}`,
        source: e.source,
        target: e.target,
        label: edgeLabel,
        type: edgeType
      }
    });
  });

  cy.elements().remove();
  cy.add(elements);

  // Run layout
  try {
    cy.layout({
      name: "dagre",
      rankDir: "LR",
      nodeSep: 60,
      rankSep: 110,
      animate: false
    }).run();
  } catch (err) {
    cy.layout({
      name: "cose",
      animate: false,
      nodeRepulsion: 4500
    }).run();
  }

  cy.fit(undefined, 40);
}

// ============================================================================
// 5. LIVE REFACTORING EXECUTION (Directly Written into Disk Files)
// ============================================================================

async function applyRefactoringToFile(filePath, sourceCode) {
  if (!filePath || !sourceCode) return false;

  try {
    const res = await fetch("/apply-refactor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file_path: filePath,
        source_code: sourceCode,
        backup: true
      })
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Server returned ${res.status}`);
    }

    const data = await res.json();
    showToast(
      "Refactoring Implemented",
      `Changes saved directly into ${data.target_written_path}`,
      "success"
    );
    return true;
  } catch (err) {
    console.error("Failed to apply refactoring directly to file:", err);
    showToast(
      "File Write Failed",
      `Could not implement changes in ${filePath}: ${err.message}`,
      "error"
    );
    return false;
  }
}

async function revertFileOnDisk(filePath, originalCode) {
  if (!filePath) return false;

  try {
    const res = await fetch("/revert-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file_path: filePath,
        original_code: originalCode || null
      })
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Server returned ${res.status}`);
    }

    const data = await res.json();
    showToast(
      "File Reverted",
      `Restored ${data.target_written_path} back to original code`,
      "info"
    );
    return true;
  } catch (err) {
    console.error("Failed to revert file:", err);
    showToast(
      "Revert Failed",
      `Could not revert ${filePath}: ${err.message}`,
      "error"
    );
    return false;
  }
}

function showToast(title, message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const card = document.createElement("div");
  card.className = `toast-card toast-${type}`;

  let iconHtml = '<i class="fa-solid fa-circle-info"></i>';
  if (type === "success") iconHtml = '<i class="fa-solid fa-circle-check"></i>';
  else if (type === "error") iconHtml = '<i class="fa-solid fa-circle-xmark"></i>';

  card.innerHTML = `
    <div class="toast-icon">${iconHtml}</div>
    <div class="toast-body">
      <div class="toast-title">${title}</div>
      <div class="toast-message">${message}</div>
    </div>
    <button class="toast-close" onclick="this.parentElement.remove()">&times;</button>
  `;

  container.appendChild(card);

  setTimeout(() => {
    if (card.parentElement) {
      card.style.opacity = "0";
      card.style.transform = "translateY(10px) scale(0.95)";
      setTimeout(() => card.remove(), 250);
    }
  }, 4000);
}

async function executeRefactorSmell(smellId) {
  const preset = PRESETS[currentPresetKey];
  if (!preset) return;

  const smell = (preset.smells || []).find(s => s.id === smellId);
  if (!smell) return;

  // 1. Visual state: set the button to real-time loading
  const cardEl = document.querySelector(`.smell-card[data-smell-id="${smellId}"]`);
  let autoRefactorBtn = null;
  let originalBtnHtml = "";
  if (cardEl) {
    autoRefactorBtn = cardEl.querySelector(".btn-auto-refactor");
    if (autoRefactorBtn) {
      originalBtnHtml = autoRefactorBtn.innerHTML;
      autoRefactorBtn.disabled = true;
      autoRefactorBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Coder Agent Running...`;
      autoRefactorBtn.style.opacity = "0.85";
      autoRefactorBtn.style.pointerEvents = "none";
    }
  }

  // Also handle modal refactor button if open
  const modalApplyBtn = document.getElementById("btn-apply-modal-refactor");
  let modalOriginalHtml = "";
  if (modalApplyBtn && !modalApplyBtn.disabled) {
    modalOriginalHtml = modalApplyBtn.innerHTML;
    modalApplyBtn.disabled = true;
    modalApplyBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Synthesizing Patch...`;
  }

  showToast(
    "Coder Agent Initiated",
    `Synthesizing real-time architectural refactoring with local Qwen-2.5-Coder for ${smell.title}...`,
    "info"
  );

  const currentCode = document.getElementById("source-code-editor").value || preset.code;
  const currentFile = preset.file || document.getElementById("current-file-label").innerText;
  const compressedYaml = document.getElementById("yaml-code-output").innerText || "";

  try {
    const res = await fetch("/refactor-smell", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source_code: currentCode,
        file_path: currentFile,
        smell_id: smell.id,
        smell_title: smell.title,
        smell_description: smell.description,
        affected_nodes: smell.nodes,
        compressed_graph_context: compressedYaml,
        apply_to_file: true,
        backup: true
      })
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Server returned HTTP ${res.status}`);
    }

    const data = await res.json();
    const cleanRefactoredCode = data.refactored_code || data.refactored_patch;

    // Cache the real-time generated code on the smell and preset
    smell.patch = data.refactored_patch || cleanRefactoredCode;
    smell.rationale = data.architectural_explanation || "Refactored implementation generated in real time by Qwen-2.5-Coder.";
    preset.refactoredCode = cleanRefactoredCode;

    // 2. Mark smell as active resolved
    activeRefactoredSmellIds.add(smellId);

    // 3. Re-render Graph: affected nodes transform from RED to GREEN
    renderGraphElements(preset.nodes || [], preset.edges || []);

    // 4. Re-render Smells List: card transforms to Refactored
    renderSmellCards(preset.smells || []);
    updateSmellHeaderCount();
    updateTreeBadge();

    // 5. Switch Editor to Refactored Clean Code
    setEditorMode("refactored");

    // 6. Focus & Pulse Refactored Nodes
    focusNodes(smell.nodes);

    // 7. Update modal contents if modal is open
    const modal = document.getElementById("modal-refactor");
    if (modal && modal.style.display !== "none") {
      document.getElementById("modal-code-patch").innerText = smell.patch;
      document.getElementById("modal-explanation-content").innerText = smell.rationale;
      if (data.llm_metrics && data.llm_metrics.duration_seconds) {
        document.getElementById("modal-llm-time").innerHTML = `<i class="fa-solid fa-stopwatch"></i> Generated in ${data.llm_metrics.duration_seconds.toFixed(2)}s`;
      }
    }

    showToast(
      "Real-Time Refactoring Complete",
      `Coder Agent generated refactored code in ${data.execution_time_seconds}s and updated ${data.target_written_path || currentFile}`,
      "success"
    );

  } catch (err) {
    console.error("Real-time refactoring error:", err);
    showToast(
      "Refactoring Error",
      `Coder Agent: ${err.message}`,
      "error"
    );

    // Reset button on error
    if (autoRefactorBtn) {
      autoRefactorBtn.disabled = false;
      autoRefactorBtn.innerHTML = originalBtnHtml;
      autoRefactorBtn.style.opacity = "";
      autoRefactorBtn.style.pointerEvents = "";
    }
  } finally {
    if (modalApplyBtn) {
      modalApplyBtn.disabled = false;
      modalApplyBtn.innerHTML = modalOriginalHtml || `<i class="fa-solid fa-floppy-disk"></i> Apply Directly to File`;
    }
  }
}

async function revertRefactorSmell(smellId) {
  const preset = PRESETS[currentPresetKey];
  if (!preset) return;

  activeRefactoredSmellIds.delete(smellId);

  // Re-render Graph
  renderGraphElements(preset.nodes || [], preset.edges || []);

  // Re-render Smells List
  renderSmellCards(preset.smells || []);
  updateSmellHeaderCount();
  updateTreeBadge();

  // If no smells are refactored, revert editor to original and restore file on disk
  if (activeRefactoredSmellIds.size === 0) {
    setEditorMode("original");
    await revertFileOnDisk(preset.file, preset.code);
  }
}

function updateTreeBadge() {
  const preset = PRESETS[currentPresetKey];
  if (!preset) return;

  const remaining = (preset.smells || []).filter(s => !activeRefactoredSmellIds.has(s.id)).length;
  const activeTreeItem = document.querySelector(`.tree-item[data-preset="${currentPresetKey}"]`);
  if (!activeTreeItem) return;

  const badge = activeTreeItem.querySelector(".badge-smell-count");
  if (!badge) return;

  if (remaining === 0) {
    badge.className = "badge-smell-count count-green";
    badge.innerHTML = `<i class="fa-solid fa-check"></i> Clean`;
  } else {
    badge.className = "badge-smell-count count-red";
    badge.innerHTML = `<i class="fa-solid fa-circle-exclamation"></i> ${remaining}`;
  }
}

function setEditorMode(mode) {
  currentEditorMode = mode;
  const preset = PRESETS[currentPresetKey];
  if (!preset) return;

  const editor = document.getElementById("source-code-editor");
  const btnOrig = document.getElementById("btn-mode-original");
  const btnRefact = document.getElementById("btn-mode-refactored");

  if (mode === "refactored") {
    if (editor) editor.value = preset.refactoredCode || preset.code;
    if (btnOrig) btnOrig.classList.remove("active");
    if (btnRefact) btnRefact.classList.add("active");
  } else {
    if (editor) editor.value = preset.code;
    if (btnOrig) btnOrig.classList.add("active");
    if (btnRefact) btnRefact.classList.remove("active");
  }
}

// ============================================================================
// 6. Cross-Highlighting Interactivity
// ============================================================================

function highlightNode(nodeId) {
  document.querySelectorAll(".cpg-card-node").forEach(card => card.classList.remove("focused"));

  const cardElem = document.getElementById(`card-${nodeId}`);
  if (cardElem) cardElem.classList.add("focused");

  const cyNode = cy.$id(nodeId);
  if (cyNode && cyNode.length > 0) {
    cy.animate({
      center: { eles: cyNode },
      zoom: 1.15,
      duration: 350
    });
  }
}

function focusNodes(nodeIds) {
  if (!nodeIds || nodeIds.length === 0) return;

  document.querySelectorAll(".cpg-card-node").forEach(card => card.classList.remove("focused"));

  const eles = cy.nodes().filter(n => nodeIds.includes(n.id()));
  nodeIds.forEach(id => {
    const card = document.getElementById(`card-${id}`);
    if (card) card.classList.add("focused");
  });

  if (eles.length > 0) {
    cy.animate({
      center: { eles: eles },
      zoom: 1.05,
      duration: 400
    });
  }
}

// ============================================================================
let currentModalSmellId = null;

function openRefactorModal(smellId) {
  const preset = PRESETS[currentPresetKey];
  const smell = (preset.smells || []).find(s => s.id === smellId) || (preset.smells ? preset.smells[0] : null);
  if (!smell) return;

  currentModalSmellId = smell.id;
  const isResolved = activeRefactoredSmellIds.has(smell.id);

  document.getElementById("modal-target-smell-title").innerText = smell.title;
  document.getElementById("modal-target-nodes").innerText = `Nodes: ${(smell.nodes || []).join(", ")}`;
  document.getElementById("modal-code-patch").innerText = smell.patch || "# Refactoring patch will be synthesized live by local Qwen-2.5-Coder when you click 'Auto-Refactor Now (AI)'.";
  document.getElementById("modal-explanation-content").innerText = smell.rationale || "Real-time AI refactoring synthesizes Single Responsibility Principle decomposition and structural smell elimination.";

  document.getElementById("modal-stat-orig").innerText = preset.nodes.length || "180";
  document.getElementById("modal-stat-retained").innerText = Math.round(preset.nodes.length * 0.35) || "35";
  document.getElementById("modal-stat-ratio").innerText = "65.0%";
  document.getElementById("modal-stat-smells").innerText = isResolved ? "Resolved" : "Active Flaw";

  const applyBtn = document.getElementById("btn-apply-modal-refactor");
  if (applyBtn) {
    if (isResolved) {
      applyBtn.innerHTML = `<i class="fa-solid fa-check"></i> Already Implemented in File`;
      applyBtn.disabled = true;
    } else {
      applyBtn.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles"></i> Auto-Refactor Now (AI)`;
      applyBtn.disabled = false;
    }
  }

  document.getElementById("modal-refactor").style.display = "flex";
}

// ============================================================================
// 8. Full Backend Pipeline Execution
// ============================================================================

async function runLivePipeline() {
  const btn = document.getElementById("btn-run-pipeline");
  const origText = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Analyzing CPG & Flaws...`;

  const code = document.getElementById("source-code-editor").value;
  const filename = document.getElementById("current-file-label").innerText || "snippet.py";
  const threshold = parseFloat(document.getElementById("slider-threshold").value);
  const kHop = parseInt(document.getElementById("slider-khop").value);
  const invokeLlm = document.getElementById("toggle-invoke-llm").checked;

  try {
    const res = await fetch("/analyze-and-refactor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file_name: filename,
        source_code: code,
        custom_threshold: threshold,
        k_hop: kHop,
        invoke_llm: invokeLlm,
        format: "yaml"
      })
    });

    if (!res.ok) throw new Error(`HTTP Error: ${res.status}`);
    const data = await res.json();

    // Ingest GNN predictions into nodes
    if (data.compressed_graph_nodes && data.compressed_graph_nodes.length > 0) {
      const gNodes = data.compressed_graph_nodes.map(n => ({
        id: `node-${n.id}`,
        type: n.type || "AST_NODE",
        line: n.line || 1,
        title: `${n.type || 'Node'}: ${n.name || n.id}`,
        code: n.code || "--",
        is_smelly: n.is_flagged_smell || false,
        smell_prob: n.is_flagged_smell ? 0.88 : 0.05
      }));

      renderGraphElements(gNodes, []);
    }

    // Update YAML output
    document.getElementById("yaml-code-output").innerText = data.compressed_graph_context || "# Context compressed.";

    // Only open modal if user explicitly checked invokeLlm checkbox
    if (invokeLlm && data.refactored_code_patch) {
      openRefactorModal(null);
      document.getElementById("modal-target-smell-title").innerText = "Pre-Generated Refactoring Patch";
      document.getElementById("modal-code-patch").innerText = data.refactored_code_patch;
      document.getElementById("modal-explanation-content").innerText = "Refactored implementation generated by Qwen-2.5-Coder:7B with Graph Constraints.";
    } else {
      showToast(
        "Flaw Detection Complete",
        `CPG extracted and flaws detected in ${data.execution_time_seconds}s. Click 'Auto-Refactor (AI)' on any smell to refactor in real-time.`,
        "success"
      );
    }

  } catch (err) {
    console.warn("Using offline preset fallback:", err);
  } finally {
    btn.disabled = false;
    btn.innerHTML = origText;
  }
}

// ============================================================================
// 9. Event Listeners Setup
// ============================================================================

function initEventListeners() {
  // 1. File Tree Click Handling
  document.querySelectorAll(".tree-item").forEach(item => {
    item.addEventListener("click", () => {
      const presetKey = item.dataset.preset;
      if (presetKey) loadPreset(presetKey);
    });
  });

  // Folder toggling
  document.querySelectorAll(".tree-folder").forEach(folder => {
    folder.addEventListener("click", () => {
      const group = folder.parentElement;
      group.classList.toggle("open");
      const arrow = folder.querySelector(".tree-arrow");
      if (arrow) {
        arrow.style.transform = group.classList.contains("open") ? "rotate(0deg)" : "rotate(-90deg)";
      }
    });
  });

  // 2. Editor Drawer Toggle
  const drawerHeader = document.getElementById("btn-toggle-editor-drawer");
  const drawerBody = document.getElementById("drawer-content-body");
  const drawerArrow = document.getElementById("icon-drawer-arrow");
  if (drawerHeader && drawerBody) {
    drawerHeader.addEventListener("click", () => {
      const isHidden = drawerBody.style.display === "none";
      drawerBody.style.display = isHidden ? "flex" : "none";
      if (drawerArrow) {
        drawerArrow.style.transform = isHidden ? "rotate(0deg)" : "rotate(180deg)";
      }
    });
  }

  // 3. Editor Mode Toggles (Original vs Refactored)
  const btnOrig = document.getElementById("btn-mode-original");
  const btnRefact = document.getElementById("btn-mode-refactored");
  if (btnOrig && btnRefact) {
    btnOrig.addEventListener("click", () => setEditorMode("original"));
    btnRefact.addEventListener("click", () => setEditorMode("refactored"));
  }

  // Sliders
  const threshSlider = document.getElementById("slider-threshold");
  if (threshSlider) {
    threshSlider.addEventListener("input", (e) => {
      document.getElementById("val-threshold").innerText = parseFloat(e.target.value).toFixed(2);
    });
  }
  const khopSlider = document.getElementById("slider-khop");
  if (khopSlider) {
    khopSlider.addEventListener("input", (e) => {
      document.getElementById("val-khop").innerText = e.target.value;
    });
  }

  // Run Button
  document.getElementById("btn-run-pipeline").addEventListener("click", runLivePipeline);

  // Canvas Tools
  document.getElementById("btn-fit-graph").addEventListener("click", () => cy && cy.fit(undefined, 40));
  document.getElementById("btn-zoom-in").addEventListener("click", () => cy && cy.zoom(cy.zoom() * 1.25));
  document.getElementById("btn-zoom-out").addEventListener("click", () => cy && cy.zoom(cy.zoom() * 0.8));
  document.getElementById("btn-reset-zoom").addEventListener("click", () => {
    if (cy) {
      cy.layout({ name: "dagre", rankDir: "LR", nodeSep: 60, rankSep: 110, animate: true }).run();
      cy.fit(undefined, 40);
    }
  });

  // YAML Overlay Toggles
  const yamlOverlay = document.getElementById("yaml-overlay");
  document.getElementById("btn-toggle-yaml").addEventListener("click", () => {
    yamlOverlay.style.display = yamlOverlay.style.display === "none" ? "flex" : "none";
  });
  document.getElementById("btn-close-yaml").addEventListener("click", () => {
    yamlOverlay.style.display = "none";
  });

  // Modals
  const refactorModal = document.getElementById("modal-refactor");
  document.getElementById("btn-close-refactor-modal").addEventListener("click", () => refactorModal.style.display = "none");
  document.getElementById("btn-close-modal-footer").addEventListener("click", () => refactorModal.style.display = "none");

  const evalModal = document.getElementById("modal-evaluation");
  document.getElementById("btn-eval-modal").addEventListener("click", () => evalModal.style.display = "flex");
  document.getElementById("btn-close-eval-modal").addEventListener("click", () => evalModal.style.display = "none");
  document.getElementById("btn-close-eval-footer").addEventListener("click", () => evalModal.style.display = "none");

  // Copy Code Button
  document.getElementById("btn-copy-patch").addEventListener("click", () => {
    const code = document.getElementById("modal-code-patch").innerText;
    navigator.clipboard.writeText(code).then(() => {
      const btn = document.getElementById("btn-copy-patch");
      btn.innerHTML = `<i class="fa-solid fa-check"></i> Copied!`;
      setTimeout(() => { btn.innerHTML = `<i class="fa-regular fa-copy"></i> Copy Code`; }, 2000);
    });
  });

  // Download Patch
  document.getElementById("btn-download-patch").addEventListener("click", () => {
    const code = document.getElementById("modal-code-patch").innerText;
    const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "nodus_refactored_patch.py";
    a.click();
  });

  // Apply Directly to File from Modal
  const btnApplyModal = document.getElementById("btn-apply-modal-refactor");
  if (btnApplyModal) {
    btnApplyModal.addEventListener("click", async () => {
      const preset = PRESETS[currentPresetKey];
      if (!preset) return;

      if (currentModalSmellId && !activeRefactoredSmellIds.has(currentModalSmellId)) {
        await executeRefactorSmell(currentModalSmellId);
        btnApplyModal.innerHTML = `<i class="fa-solid fa-check"></i> Refactored in ${preset.file}`;
        setTimeout(() => {
          document.getElementById("modal-refactor").style.display = "none";
        }, 1200);
      } else {
        btnApplyModal.disabled = true;
        btnApplyModal.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Writing to disk...`;
        const codeToApply = document.getElementById("modal-code-patch").innerText;
        const ok = await applyRefactoringToFile(preset.file, codeToApply);
        if (ok) {
          btnApplyModal.innerHTML = `<i class="fa-solid fa-check"></i> Implemented in ${preset.file}`;
          setTimeout(() => {
            document.getElementById("modal-refactor").style.display = "none";
          }, 900);
        } else {
          btnApplyModal.disabled = false;
          btnApplyModal.innerHTML = `<i class="fa-solid fa-floppy-disk"></i> Apply Directly to File`;
        }
      }
    });
  }

  // Save Editor Directly to File on Disk
  const btnSaveEditor = document.getElementById("btn-save-editor-to-disk");
  if (btnSaveEditor) {
    btnSaveEditor.addEventListener("click", async () => {
      const preset = PRESETS[currentPresetKey];
      if (!preset) return;
      const editorCode = document.getElementById("source-code-editor").value;
      await applyRefactoringToFile(preset.file, editorCode);
    });
  }
}

