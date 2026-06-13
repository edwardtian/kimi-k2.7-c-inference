#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <errno.h>

#include "kimi.h"

/* ================================================================
 * Configuration
 * ================================================================ */
#define KIMI_SERVER_DEFAULT_PORT       8080
#define KIMI_SERVER_MAX_CONNECTIONS    128
#define KIMI_SERVER_MAX_HEADERS        64
#define KIMI_SERVER_MAX_BODY          (256 * 1024 * 1024)  /* 256 MB */
#define KIMI_SERVER_RING_SIZE          65536

/* ================================================================
 * HTTP parser (minimal, no external deps)
 * ================================================================ */
typedef struct {
    char method[16];
    char path[4096];
    char headers[KIMI_SERVER_MAX_HEADERS][2][1024];  /* [n][0]=key, [n][1]=val */
    int  n_headers;
    char *body;
    size_t body_len;
    int   body_capacity;
} http_request;

typedef struct {
    int   status;
    char  content_type[64];
    char *body;
    size_t body_len;
    int   body_capacity;
    int   chunked;
} http_response;

/* Parse an HTTP request */
static int http_parse(const char *buf, size_t len, http_request *req) {
    const char *p = buf;
    const char *end = buf + len;

    /* Method */
    const char *method_start = p;
    while (p < end && *p != ' ') p++;
    if (p >= end) return -1;
    size_t method_len = p - method_start;
    if (method_len >= sizeof(req->method)) method_len = sizeof(req->method) - 1;
    memcpy(req->method, method_start, method_len);
    req->method[method_len] = '\0';
    p++; /* skip space */

    /* Path */
    const char *path_start = p;
    while (p < end && *p != ' ') p++;
    if (p >= end) return -1;
    size_t path_len = p - path_start;
    if (path_len >= sizeof(req->path)) path_len = sizeof(req->path) - 1;
    memcpy(req->path, path_start, path_len);
    req->path[path_len] = '\0';
    p++; /* skip space */

    /* Skip HTTP version line */
    while (p < end && *p != '\n') p++;
    if (p < end) p++; /* skip \n */

    /* Parse headers */
    req->n_headers = 0;
    while (p < end) {
        /* Skip \r if present */
        if (*p == '\r') p++;
        if (*p == '\n') { p++; break; }  /* end of headers */

        const char *key_start = p;
        while (p < end && *p != ':') p++;
        if (p >= end) break;
        size_t key_len = p - key_start;
        if (key_len >= sizeof(req->headers[req->n_headers][0]))
            key_len = sizeof(req->headers[req->n_headers][0]) - 1;
        memcpy(req->headers[req->n_headers][0], key_start, key_len);
        req->headers[req->n_headers][0][key_len] = '\0';
        p++; /* skip : */

        /* Skip whitespace */
        while (p < end && (*p == ' ' || *p == '\t')) p++;

        const char *val_start = p;
        while (p < end && *p != '\r' && *p != '\n') p++;
        size_t val_len = p - val_start;
        if (val_len >= sizeof(req->headers[req->n_headers][1]))
            val_len = sizeof(req->headers[req->n_headers][1]) - 1;
        memcpy(req->headers[req->n_headers][1], val_start, val_len);
        req->headers[req->n_headers][1][val_len] = '\0';

        /* Skip line ending */
        if (*p == '\r') p++;
        if (*p == '\n') p++;

        req->n_headers++;
    }

    /* Body is everything after the blank line */
    req->body = (char*)(p);
    req->body_len = end - p;
    req->body_capacity = 0;

    return 0;
}

/* Find a header value */
static const char *http_header(http_request *req, const char *key) {
    for (int i = 0; i < req->n_headers; i++) {
        if (strcasecmp(req->headers[i][0], key) == 0)
            return req->headers[i][1];
    }
    return NULL;
}

/* ================================================================
 * Minimal JSON parser
 * ================================================================ */
typedef enum {
    JSON_NULL,
    JSON_BOOL,
    JSON_NUMBER,
    JSON_STRING,
    JSON_ARRAY,
    JSON_OBJECT,
} json_type;

typedef struct json_value_s {
    json_type type;
    union {
        int bool_val;
        double number_val;
        char *string_val;   /* malloc'd */
    };
    struct json_value_s *parent;
    struct json_value_s *next;   /* sibling in array/object */
    struct json_value_s *child;  /* first child in array/object */
    int n_children;
} json_value;

static json_value *json_parse(const char *str, const char **end);
static void json_free(json_value *v);

/* Forward declarations for recursive parse */
static json_value *json_parse_value(const char **p);

static void json_skip_ws(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++;
}

static json_value *json_new(json_type type) {
    json_value *v = calloc(1, sizeof(json_value));
    if (!v) return NULL;
    v->type = type;
    return v;
}

static json_value *json_parse_string(const char **p) {
    json_value *v = json_new(JSON_STRING);
    if (!v) return NULL;

    (*p)++; /* skip opening quote */
    const char *start = *p;
    size_t len = 0;

    while (**p) {
        if (**p == '"' && *(*p - 1) != '\\') break;
        if (**p == '\\') {
            /* skip escape */
            (*p)++;
            if (**p) (*p)++;
            len += 2;
        } else {
            (*p)++;
            len++;
        }
    }

    v->string_val = strndup(start, *p - start);
    if (**p == '"') (*p)++;
    return v;
}

static json_value *json_parse_number(const char **p) {
    json_value *v = json_new(JSON_NUMBER);
    if (!v) return NULL;

    const char *start = *p;
    int is_float = 0;
    while (**p && (**p == '-' || **p == '.' || (**p >= '0' && **p <= '9') ||
                  **p == 'e' || **p == 'E')) {
        if (**p == '.' || **p == 'e' || **p == 'E') is_float = 1;
        (*p)++;
    }

    char *num = strndup(start, *p - start);
    if (is_float) v->number_val = strtod(num, NULL);
    else v->number_val = (double)atoll(num);
    free(num);
    return v;
}

static json_value *json_parse_array(const char **p) {
    json_value *v = json_new(JSON_ARRAY);
    if (!v) return NULL;
    (*p)++; /* skip [ */
    json_skip_ws(p);

    json_value **tail = &v->child;
    while (**p && **p != ']') {
        json_value *elem = json_parse_value(p);
        if (!elem) { json_free(v); return NULL; }
        *tail = elem;
        tail = &elem->next;
        v->n_children++;
        json_skip_ws(p);
        if (**p == ',') {
            (*p)++;
            json_skip_ws(p);
        }
    }
    if (**p == ']') (*p)++;
    return v;
}

static json_value *json_parse_object(const char **p) {
    json_value *v = json_new(JSON_OBJECT);
    if (!v) return NULL;
    (*p)++; /* skip { */
    json_skip_ws(p);

    json_value **tail = &v->child;
    while (**p && **p != '}') {
        json_value *key = json_parse_string(p);
        if (!key) { json_free(v); return NULL; }
        json_skip_ws(p);
        if (**p == ':') (*p)++;
        json_skip_ws(p);
        json_value *val = json_parse_value(p);
        if (!val) { json_free(key); json_free(v); return NULL; }
        key->next = val;  /* key->next points to value */
        *tail = key;
        tail = &val->next;
        v->n_children++;
        json_skip_ws(p);
        if (**p == ',') {
            (*p)++;
            json_skip_ws(p);
        }
    }
    if (**p == '}') (*p)++;
    return v;
}

static json_value *json_parse_value(const char **p) {
    json_skip_ws(p);
    switch (**p) {
        case '"': return json_parse_string(p);
        case '[': return json_parse_array(p);
        case '{': return json_parse_object(p);
        case 't': (*p += 4); return json_new(JSON_BOOL); /* true */
        case 'f': (*p += 5); { json_value *v = json_new(JSON_BOOL); v->bool_val = 0; return v; } /* false */
        case 'n': (*p += 4); return json_new(JSON_NULL); /* null */
        default:
            if (**p == '-' || (**p >= '0' && **p <= '9'))
                return json_parse_number(p);
            return NULL;
    }
}

json_value *json_parse(const char *str, const char **end) {
    const char *p = str;
    json_skip_ws(&p);
    json_value *v = json_parse_value(&p);
    if (end) *end = p;
    return v;
}

void json_free(json_value *v) {
    if (!v) return;
    json_value *c = v->child;
    while (c) {
        json_value *next = c->next;
        if (c->type == JSON_STRING) free(c->string_val);
        json_free(c);
        c = next;
    }
    if (v->type == JSON_STRING) free(v->string_val);
    free(v);
}

/* Find object value by key */
static json_value *json_obj_get(json_value *obj, const char *key) {
    if (!obj || obj->type != JSON_OBJECT) return NULL;
    for (json_value *c = obj->child; c; c = c->next->next) {
        if (c->type == JSON_STRING && strcmp(c->string_val, key) == 0)
            return c->next;  /* value is next sibling */
    }
    return NULL;
}

/* Get string value */
static const char *json_val_string(json_value *v) {
    if (!v || v->type != JSON_STRING) return NULL;
    return v->string_val;
}

static double json_val_number(json_value *v) {
    if (!v || v->type != JSON_NUMBER) return 0;
    return v->number_val;
}

static int json_val_bool(json_value *v) {
    if (!v || v->type != JSON_BOOL) return 0;
    return v->bool_val;
}

/* ================================================================
 * Chat template for Kimi K2.7
 * ================================================================ */
static char *render_chat_template(json_value *messages,
                                   const char *system_prompt,
                                   size_t *out_len) {
    /* K2.7 chat template:
     *   System: {system}\n\n
     *   User: {user}\n\n
     *   Assistant: {assistant}\n\n
     *   User: ...\n\n
     *   Assistant:
     */
    size_t capacity = 65536;
    char *buf = malloc(capacity);
    if (!buf) return NULL;
    size_t pos = 0;

    /* System prompt */
    if (system_prompt && system_prompt[0]) {
        pos += snprintf(buf + pos, capacity - pos,
                        "System: %s\n\n", system_prompt);
    } else {
        pos += snprintf(buf + pos, capacity - pos,
                        "System: You are Kimi, an AI assistant created by Moonshot AI.\n\n");
    }

    /* Messages */
    if (messages && messages->type == JSON_ARRAY) {
        for (json_value *msg = messages->child; msg; msg = msg->next) {
            const char *role = json_val_string(json_obj_get(msg, "role"));
            json_value *content_val = json_obj_get(msg, "content");

            if (!role) continue;

            if (strcmp(role, "user") == 0) {
                /* Content can be string or array */
                if (content_val && content_val->type == JSON_STRING) {
                    pos += snprintf(buf + pos, capacity - pos,
                                    "User: %s\n\n", content_val->string_val);
                } else if (content_val && content_val->type == JSON_ARRAY) {
                    /* Multi-modal content — extract text parts */
                    for (json_value *part = content_val->child; part; part = part->next) {
                        json_value *type_val = json_obj_get(part, "type");
                        if (type_val && strcmp(json_val_string(type_val), "text") == 0) {
                            json_value *text = json_obj_get(part, "text");
                            if (text) {
                                pos += snprintf(buf + pos, capacity - pos, "%s", text->string_val);
                            }
                        }
                        /* Skip image/video for now */
                    }
                    pos += snprintf(buf + pos, capacity - pos, "\n\n");
                }
            } else if (strcmp(role, "assistant") == 0) {
                pos += snprintf(buf + pos, capacity - pos,
                                "Assistant: ");
                if (content_val && content_val->type == JSON_STRING) {
                    pos += snprintf(buf + pos, capacity - pos, "%s", content_val->string_val);
                }
                pos += snprintf(buf + pos, capacity - pos, "\n\n");
            }
        }
    }

    /* Final assistant turn */
    pos += snprintf(buf + pos, capacity - pos, "Assistant:");

    *out_len = pos;
    return buf;
}

/* ================================================================
 * Server state
 * ================================================================ */
typedef struct {
    int listen_fd;
    int port;
    kimi_engine *engine;
    kimi_session *session;
    pthread_mutex_t session_mutex;
    pthread_cond_t session_cond;
    int running;
} kimi_server;

static kimi_server server;

/* ================================================================
 * Ring buffer for streaming tokens
 * ================================================================ */
typedef struct {
    char   *data;
    int     head;
    int     tail;
    int     count;
    int     capacity;
    pthread_mutex_t mutex;
    pthread_cond_t  cond;
    int     done;
} ring_buffer;

static ring_buffer *ring_new(int capacity) {
    ring_buffer *r = calloc(1, sizeof(ring_buffer));
    if (!r) return NULL;
    r->data = calloc(capacity, 1);
    r->capacity = capacity;
    r->head = 0;
    r->tail = 0;
    r->count = 0;
    r->done = 0;
    pthread_mutex_init(&r->mutex, NULL);
    pthread_cond_init(&r->cond, NULL);
    return r;
}

static void ring_push(ring_buffer *r, const char *data, int len) {
    pthread_mutex_lock(&r->mutex);
    for (int i = 0; i < len; i++) {
        while (r->count >= r->capacity) {
            pthread_cond_wait(&r->cond, &r->mutex);
        }
        r->data[r->head] = data[i];
        r->head = (r->head + 1) % r->capacity;
        r->count++;
    }
    pthread_cond_broadcast(&r->cond);
    pthread_mutex_unlock(&r->mutex);
}

static int ring_pop(ring_buffer *r, char *out, int max_len) {
    pthread_mutex_lock(&r->mutex);
    int n = 0;
    while (n < max_len && r->count > 0) {
        out[n++] = r->data[r->tail];
        r->tail = (r->tail + 1) % r->capacity;
        r->count--;
    }
    pthread_cond_broadcast(&r->cond);
    pthread_mutex_unlock(&r->mutex);
    return n;
}

static int ring_wait(ring_buffer *r) {
    pthread_mutex_lock(&r->mutex);
    while (r->count == 0 && !r->done) {
        pthread_cond_wait(&r->cond, &r->mutex);
    }
    int has_data = r->count > 0;
    pthread_mutex_unlock(&r->mutex);
    return has_data;
}

static void ring_done(ring_buffer *r) {
    pthread_mutex_lock(&r->mutex);
    r->done = 1;
    pthread_cond_broadcast(&r->cond);
    pthread_mutex_unlock(&r->mutex);
}

static void ring_free(ring_buffer *r) {
    if (!r) return;
    free(r->data);
    pthread_mutex_destroy(&r->mutex);
    pthread_cond_destroy(&r->cond);
    free(r);
}

/* ================================================================
 * Streaming inference callback
 * ================================================================ */
typedef struct {
    ring_buffer *ring;
    int client_fd;
} stream_ctx;

static int stream_progress(const char *token, void *user_data) {
    stream_ctx *ctx = (stream_ctx*)user_data;
    if (ctx->ring) {
        ring_push(ctx->ring, token, strlen(token));
    }
    return 0;
}

/* ================================================================
 * HTTP response helpers
 * ================================================================ */
static void http_send_response(int fd, http_response *resp) {
    char header[4096];
    int n;

    if (resp->chunked) {
        n = snprintf(header, sizeof(header),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Transfer-Encoding: chunked\r\n"
                     "Connection: keep-alive\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Headers: *\r\n"
                     "\r\n",
                     resp->status,
                     resp->status == 200 ? "OK" : "Internal Server Error",
                     resp->content_type);
        send(fd, header, n, MSG_NOSIGNAL);
    } else {
        n = snprintf(header, sizeof(header),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Connection: keep-alive\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Headers: *\r\n"
                     "\r\n",
                     resp->status,
                     resp->status == 200 ? "OK" : "Internal Server Error",
                     resp->content_type,
                     resp->body_len);
        send(fd, header, n, MSG_NOSIGNAL);
        if (resp->body && resp->body_len > 0)
            send(fd, resp->body, resp->body_len, MSG_NOSIGNAL);
    }
}

static void http_send_chunk(int fd, const char *data, size_t len) {
    char chunk_header[32];
    int n = snprintf(chunk_header, sizeof(chunk_header), "%zx\r\n", len);
    send(fd, chunk_header, n, MSG_NOSIGNAL);
    if (len > 0) send(fd, data, len, MSG_NOSIGNAL);
    send(fd, "\r\n", 2, MSG_NOSIGNAL);
}

/* ================================================================
 * Request handlers
 * ================================================================ */

/* GET /v1/models */
static void handle_models(int fd) {
    char body[4096];
    int n = snprintf(body, sizeof(body),
                     "{\"object\":\"list\",\"data\":["
                     "{\"id\":\"kimi-k2.7-code\",\"object\":\"model\","
                     "\"owned_by\":\"moonshotai\"}]}");
    http_response resp = {
        .status = 200,
        .content_type = "application/json",
        .body = body,
        .body_len = n,
    };
    http_send_response(fd, &resp);
}

/* GET /health */
static void handle_health(int fd) {
    const char *body = "{\"status\":\"ok\"}";
    http_response resp = {
        .status = 200,
        .content_type = "application/json",
        .body = (char*)body,
        .body_len = strlen(body),
    };
    http_send_response(fd, &resp);
}

/* Forward declarations */
static void handle_connection(int fd);

/* ================================================================
 * Thread start functions
 * ================================================================ */
static void *connection_thread(void *arg) {
    int fd = *(int*)arg;
    free(arg);
    handle_connection(fd);
    return NULL;
}

static void *thread_worker(void *arg) {
    (void)arg;
    /* Inference thread placeholder */
    return NULL;
}

/* POST /v1/chat/completions */
static void handle_chat(int fd, http_request *req) {
    /* Parse JSON body */
    const char *end;
    json_value *root = json_parse(req->body, &end);
    if (!root || root->type != JSON_OBJECT) {
        const char *err = "{\"error\":{\"message\":\"invalid JSON\",\"type\":\"invalid_request\"}}";
        http_response resp = {
            .status = 400,
            .content_type = "application/json",
            .body = (char*)err,
            .body_len = strlen(err),
        };
        http_send_response(fd, &resp);
        json_free(root);
        return;
    }

    /* Extract parameters */
    json_value *messages_val   = json_obj_get(root, "messages");
    json_value *stream_val     = json_obj_get(root, "stream");
    json_value *max_tokens_val = json_obj_get(root, "max_tokens");
    json_value *temp_val       = json_obj_get(root, "temperature");
    json_value *top_p_val      = json_obj_get(root, "top_p");
    json_value *system_val     = json_obj_get(root, "system");

    int stream = json_val_bool(stream_val);
    int max_tokens = max_tokens_val ? (int)json_val_number(max_tokens_val) : 4096;
    float temperature = temp_val ? (float)json_val_number(temp_val) : 1.0f;
    float top_p = top_p_val ? (float)json_val_number(top_p_val) : 0.95f;

    /* Render chat template */
    size_t prompt_len;
    char *prompt = render_chat_template(
        messages_val,
        system_val ? json_val_string(system_val) : NULL,
        &prompt_len);

    /* Tokenize prompt */
    kimi_tokens tokens = {0};
    kimi_tokenize(server.engine, prompt, &tokens);

    /* Streaming setup */
    ring_buffer *ring = NULL;
    stream_ctx sctx = {0};
    int thread_running = 1;

    if (stream) {
        ring = ring_new(KIMI_SERVER_RING_SIZE);
        sctx.ring = ring;
        sctx.client_fd = fd;

        /* Send headers */
        http_response resp = {
            .status = 200,
            .content_type = "text/event-stream",
            .chunked = 1,
        };
        http_send_response(fd, &resp);
    }

    /* Run inference in a thread */
    pthread_t inf_thread;
    /* For now, inference is a no-op since the model graph isn't implemented yet */
    pthread_create(&inf_thread, NULL, thread_worker, &sctx);
    /* Wait for completion */
    pthread_join(inf_thread, NULL);

    if (stream) {
        http_send_chunk(fd, "data: [DONE]\n\n", 14);
        ring_done(ring);
        ring_free(ring);
    } else {
        /* Non-streaming: render full output */
        char body[65536];
        int n = snprintf(body, sizeof(body),
                         "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\","
                         "\"choices\":[{\"index\":0,\"message\":{"
                         "\"role\":\"assistant\",\"content\":\"(placeholder)\","
                         "\"reasoning\":\"\"}}]}");
        http_response resp = {
            .status = 200,
            .content_type = "application/json",
            .body = body,
            .body_len = n,
        };
        http_send_response(fd, &resp);
    }

    json_free(root);
    free(prompt);
    if (tokens.ids) free(tokens.ids);
}

/* ================================================================
 * Main server loop
 * ================================================================ */
static void *worker_thread(void *arg) {
    (void)arg;
    /* This thread owns the session and processes inference jobs */
    /* For now, it's a simple loop that sleeps */
    while (server.running) {
        usleep(10000);
    }
    return NULL;
}

static void handle_connection(int fd) {
    /* Read HTTP request */
    char buf[KIMI_SERVER_MAX_BODY];
    size_t pos = 0;
    int timeout = 0;

    /* Read headers first */
    while (pos < sizeof(buf) - 1) {
        ssize_t n = read(fd, buf + pos, sizeof(buf) - 1 - pos);
        if (n <= 0) { timeout = 1; break; }
        pos += n;
        buf[pos] = '\0';

        /* Check for end of headers */
        if (pos >= 4 && memcmp(buf + pos - 4, "\r\n\r\n", 4) == 0)
            break;
    }

    if (timeout) {
        close(fd);
        return;
    }

    /* Parse request */
    http_request req = {0};
    if (http_parse(buf, pos, &req) != 0) {
        close(fd);
        return;
    }

    /* Read body if Content-Length is present */
    const char *cl = http_header(&req, "Content-Length");
    if (cl) {
        size_t body_needed = atol(cl);
        size_t body_have = pos - (req.body - buf);
        while (body_have < body_needed && pos < sizeof(buf) - 1) {
            ssize_t n = read(fd, buf + pos, sizeof(buf) - 1 - pos);
            if (n <= 0) break;
            pos += n;
            body_have = pos - (req.body - buf);
        }
    }

    /* CORS preflight */
    if (strcmp(req.method, "OPTIONS") == 0) {
        const char *cors = "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: *\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Content-Length: 0\r\n\r\n";
        send(fd, cors, strlen(cors), MSG_NOSIGNAL);
        close(fd);
        return;
    }

    /* Route request */
    if (strcmp(req.method, "GET") == 0) {
        if (strcmp(req.path, "/v1/models") == 0) {
            handle_models(fd);
        } else if (strcmp(req.path, "/health") == 0) {
            handle_health(fd);
        } else {
            /* 404 */
            const char *err = "{\"error\":{\"message\":\"not found\"}}";
            http_response resp = { .status = 404, .content_type = "application/json",
                                   .body = (char*)err, .body_len = strlen(err) };
            http_send_response(fd, &resp);
        }
    } else if (strcmp(req.method, "POST") == 0) {
        if (strcmp(req.path, "/v1/chat/completions") == 0) {
            handle_chat(fd, &req);
        } else {
            const char *err = "{\"error\":{\"message\":\"not found\"}}";
            http_response resp = { .status = 404, .content_type = "application/json",
                                   .body = (char*)err, .body_len = strlen(err) };
            http_send_response(fd, &resp);
        }
    }

    close(fd);
}

/* ================================================================
 * Server lifecycle
 * ================================================================ */
static int server_start(kimi_engine *e, int port) {
    server.engine = e;
    server.port = port;
    server.running = 1;

    /* Create session */
    server.session = kimi_session_new(e, e->config.ctx_size);
    if (!server.session) {
        fprintf(stderr, "error: failed to create session\n");
        return -1;
    }

    pthread_mutex_init(&server.session_mutex, NULL);
    pthread_cond_init(&server.session_cond, NULL);

    /* Start worker thread */
    pthread_t worker;
    pthread_create(&worker, NULL, worker_thread, NULL);
    pthread_detach(worker);

    /* Create listen socket */
    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        perror("socket");
        return -1;
    }

    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);

    if (bind(listen_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("bind");
        close(listen_fd);
        return -1;
    }

    if (listen(listen_fd, 128) < 0) {
        perror("listen");
        close(listen_fd);
        return -1;
    }

    fprintf(stderr, "kimi-server: listening on http://0.0.0.0:%d\n", port);
    fprintf(stderr, "kimi-server: model: %s\n", "kimi-k2.7-code");
    fprintf(stderr, "kimi-server: context: %d tokens\n", e->config.ctx_size);

    /* Accept loop */
    while (server.running) {
        struct sockaddr_in client_addr;
        socklen_t client_len = sizeof(client_addr);
        int client_fd = accept(listen_fd, (struct sockaddr*)&client_addr, &client_len);
        if (client_fd < 0) {
            if (errno == EINTR) break;
            perror("accept");
            continue;
        }

        /* Set TCP_NODELAY for low latency */
        int optval = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &optval, sizeof(optval));

        /* Handle in a separate thread */
        pthread_t t;
        int *fd_ptr = malloc(sizeof(int));
        *fd_ptr = client_fd;
        pthread_create(&t, NULL, connection_thread, fd_ptr);
        pthread_detach(t);
    }

    close(listen_fd);
    return 0;
}

/* ================================================================
 * Main entry point
 * ================================================================ */
int main(int argc, char **argv) {
    const char *model_path = NULL;
    int port = KIMI_SERVER_DEFAULT_PORT;
    kimi_gpu_options gpu_opts = {0};

    /* Parse arguments */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc)
            model_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr, "Usage: %s -m <model.gguf> [options]\n", argv[0]);
            fprintf(stderr, "  -m, --model    Path to GGUF model file\n");
            fprintf(stderr, "  -p, --port     HTTP port (default: %d)\n", KIMI_SERVER_DEFAULT_PORT);
            return 0;
        }
    }

    if (!model_path) {
        fprintf(stderr, "error: no model specified (use -m)\n");
        return 1;
    }

    /* Load engine */
    kimi_engine *e = kimi_engine_init(model_path, NULL, &gpu_opts);
    if (!e) {
        fprintf(stderr, "error: failed to load model\n");
        return 1;
    }

    /* Start server */
    int ret = server_start(e, port);

    /* Cleanup */
    kimi_session_free(server.session);
    kimi_engine_free(e);

    return ret;
}
