#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>

#include "kimi.h"

/* ================================================================
 * CLI: interactive chat with Kimi K2.7
 * ================================================================ */

static volatile int cancel_requested = 0;

static void handle_sigint(int sig) {
    (void)sig;
    cancel_requested = 1;
}

static int cancel_cb(void *user_data) {
    (void)user_data;
    return cancel_requested;
}

static int progress_cb(const char *token, void *user_data) {
    (void)user_data;
    printf("%s", token);
    fflush(stdout);
    return 0;
}

static void print_help(void) {
    printf("Kimi K2.7 Code CLI v%s\n", KIMI_VERSION);
    printf("Usage: kimi -m <model.gguf> [options]\n");
    printf("Options:\n");
    printf("  -m, --model     Path to GGUF model file\n");
    printf("  -p, --prompt    Prompt text (non-interactive)\n");
    printf("  -n, --tokens    Max tokens to generate (default: 4096)\n");
    printf("  --temp          Temperature (default: 1.0)\n");
    printf("  --top-p         Top-p sampling (default: 0.95)\n");
    printf("  --min-p         Min-p sampling (default: 0.05)\n");
    printf("  --seed          Random seed (default: 0 = time-based)\n");
    printf("  --interactive   Interactive chat mode\n");
    printf("  --ctx           Context size (default: model default)\n");
    printf("  --help, -h      Show this help\n");
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = NULL;
    int n_tokens = 4096;
    float temperature = 1.0f;
    float top_p = 0.95f;
    float min_p = 0.05f;
    int seed = 0;
    int interactive = 0;
    int ctx_size = 0;

    /* Parse args */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc)
            model_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc)
            prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc)
            n_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc)
            temperature = atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc)
            top_p = atof(argv[++i]);
        else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc)
            min_p = atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            seed = atoi(argv[++i]);
        else if (strcmp(argv[i], "--interactive") == 0)
            interactive = 1;
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc)
            ctx_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_help();
            return 0;
        }
    }

    if (!model_path) {
        fprintf(stderr, "error: no model specified (use -m)\n");
        print_help();
        return 1;
    }

    /* Load engine */
    kimi_gpu_options gpu_opts = {0};
    kimi_engine *e = kimi_engine_init(model_path, NULL, &gpu_opts);
    if (!e) {
        fprintf(stderr, "error: failed to load model\n");
        return 1;
    }

    /* Create session */
    if (ctx_size == 0) ctx_size = e->config.ctx_size;
    kimi_session *s = kimi_session_new(e, ctx_size);
    if (!s) {
        fprintf(stderr, "error: failed to create session\n");
        kimi_engine_free(e);
        return 1;
    }

    /* Set up signal handler */
    signal(SIGINT, handle_sigint);

    if (interactive) {
        /* Interactive chat */
        printf("Kimi K2.7 Code interactive chat\n");
        printf("Type your prompts. Ctrl+C to exit.\n\n");

        char input[65536];
        while (!cancel_requested) {
            printf("User: ");
            fflush(stdout);

            if (!fgets(input, sizeof(input), stdin)) break;
            input[strcspn(input, "\n")] = 0;
            if (strlen(input) == 0) continue;

            /* Tokenize */
            kimi_tokens prompt_tokens = {0};
            kimi_tokenize(e, input, &prompt_tokens);

            /* Run inference */
            kimi_tokens result = {0};
            cancel_requested = 0;
            printf("Assistant: ");
            fflush(stdout);

            kimi_session_sync(s, &prompt_tokens, n_tokens,
                              temperature, top_p, min_p, seed,
                              &result, progress_cb, cancel_cb, NULL);

            printf("\n\n");
            free(prompt_tokens.ids);
            free(result.ids);
        }
    } else if (prompt) {
        /* One-shot prompt */
        kimi_tokens prompt_tokens = {0};
        kimi_tokenize(e, prompt, &prompt_tokens);

        kimi_tokens result = {0};
        kimi_session_sync(s, &prompt_tokens, n_tokens,
                          temperature, top_p, min_p, seed,
                          &result, progress_cb, cancel_cb, NULL);

        printf("\n");
        free(prompt_tokens.ids);
        free(result.ids);
    } else {
        fprintf(stderr, "error: no prompt specified (use -p or --interactive)\n");
    }

    kimi_session_free(s);
    kimi_engine_free(e);
    return 0;
}
