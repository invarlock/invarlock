/*
 * Optional CPython encoder for InvarLock's existing canonical_json_bytes.
 * A return value of None asks the caller to run the reference implementation.
 * No parser, trusted state, shared cache, external calls or file I/O.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(Py_GIL_DISABLED) || defined(Py_LIMITED_API)
#error "This implementation requires ordinary GIL-enabled CPython headers"
#endif

#if defined(__clang__) && !defined(INVARLOCK_SCALAR)
# if __has_builtin(__builtin_reduce_or) && __has_attribute(ext_vector_type)
#  define HAVE_VECTOR_SCAN 1
# endif
#endif

/* These are accelerator budgets only. The Python contracts own all limits. */
#define MAX_BYTES ((size_t)64 * 1024 * 1024)
#define MAX_KEYS 32768
#define MAX_DEPTH 32

typedef struct {
    char *data;
    size_t used;
    size_t capacity;
    Py_ssize_t live_keys;
    char local[512];
} Buffer;

static int
append(Buffer *b, const char *text, size_t length)
{
    if (length > MAX_BYTES - b->used) {
        return 0;
    }
    size_t need = b->used + length;
    if (need > b->capacity) {
        size_t capacity = b->capacity * 2;
        if (capacity < need) {
            capacity = need + 64;
        }
        if (capacity > MAX_BYTES) {
            capacity = MAX_BYTES;
        }
        char *old = b->data == b->local ? NULL : b->data;
        char *next = PyMem_Realloc(old, capacity);
        if (next == NULL) {
            PyErr_NoMemory();
            return 0;
        }
        if (old == NULL) {
            memcpy(next, b->local, b->used);
        }
        b->data = next;
        b->capacity = capacity;
    }
    memcpy(b->data + b->used, text, length);
    b->used = need;
    return 1;
}

#define LITERAL(b, text) append((b), (text), sizeof(text) - 1)

static int
quoted(Buffer *b, const char *text, size_t length)
{
    if (!LITERAL(b, "\"")) {
        return 0;
    }
    size_t start = 0;
    size_t i = 0;
    size_t escapes = 0;
    while (i < length) {
#ifdef HAVE_VECTOR_SCAN
        /* UTF-8 continuation bytes cannot contain any ASCII escapes. */
        typedef unsigned char Vec __attribute__((ext_vector_type(16)));
        while (length - i >= 16) {
            Vec bytes;
            memcpy(&bytes, text + i, sizeof(bytes));
            Vec special = (Vec)((bytes < 32) | (bytes == 34) | (bytes == 92));
            if (__builtin_reduce_or(special)) {
                break;
            }
            i += 16;
        }
        if (i == length) {
            break;
        }
#endif
        unsigned char c = (unsigned char)text[i++];
        if (c >= 32 && c != '"' && c != '\\') {
            continue;
        }
        /* Dense escapes favour the reference encoder. Bail out early. */
        if (length >= 512 && ++escapes >= 16 && escapes * 8 > i) {
            return 0;
        }
        if (!append(b, text + start, i - start - 1)) {
            return 0;
        }
        start = i;
        char escaped[6] = {'\\', 0, '0', '0', 0, 0};
        switch (c) {
        case '"':
        case '\\': escaped[1] = (char)c; break;
        case '\b': escaped[1] = 'b'; break;
        case '\t': escaped[1] = 't'; break;
        case '\n': escaped[1] = 'n'; break;
        case '\f': escaped[1] = 'f'; break;
        case '\r': escaped[1] = 'r'; break;
        default:
            escaped[1] = 'u';
            escaped[4] = "0123456789abcdef"[c >> 4];
            escaped[5] = "0123456789abcdef"[c & 15];
        }
        if (!append(b, escaped, escaped[1] == 'u' ? 6 : 2)) {
            return 0;
        }
    }
    return append(b, text + start, length - start) && LITERAL(b, "\"");
}

static int
emit_string(Buffer *b, PyObject *value)
{
    size_t chars = (size_t)PyUnicode_GET_LENGTH(value);
    if (chars > MAX_BYTES - b->used) {
        return 0;
    }
    if (PyUnicode_IS_ASCII(value)) {
        return quoted(b, (const char *)PyUnicode_1BYTE_DATA(value), chars);
    }
    /* Bound temporary UTF-8 allocation and avoid attaching a second cached
       representation to every non-ASCII prompt for the life of the plan. */
    if (chars > MAX_BYTES / 4) {
        return 0;
    }
    PyObject *utf8 = PyUnicode_AsUTF8String(value);
    if (utf8 == NULL) {
        return 0;
    }
    int ok = quoted(b, PyBytes_AS_STRING(utf8), (size_t)PyBytes_GET_SIZE(utf8));
    Py_DECREF(utf8);
    return ok;
}

static int emit(Buffer *, PyObject *, int);

static int
emit_dict(Buffer *b, PyObject *value, int depth)
{
    Py_ssize_t n = PyDict_Size(value);
    if (n < 0 || n > MAX_KEYS - b->live_keys || !LITERAL(b, "{")) {
        return 0;
    }
    PyObject *keys = PyDict_Keys(value);
    if (keys == NULL) {
        return 0;
    }
    int ok = 0;
    b->live_keys += n;
    if (PyList_GET_SIZE(keys) != n) {
        goto done;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!PyUnicode_CheckExact(PyList_GET_ITEM(keys, i))) {
            goto done;
        }
    }
    if (n > 1 && PyList_Sort(keys) < 0) {
        goto done;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *key = PyList_GET_ITEM(keys, i);
        if ((i && !LITERAL(b, ",")) || !emit_string(b, key) || !LITERAL(b, ":")) {
            goto done;
        }
        PyObject *member = PyDict_GetItemWithError(value, key);
        if (member == NULL) {
            goto done;
        }
        Py_INCREF(member);
        int emitted = emit(b, member, depth + 1);
        Py_DECREF(member);
        if (!emitted) {
            goto done;
        }
    }
    ok = PyDict_Size(value) == n && LITERAL(b, "}");
done:
    b->live_keys -= n;
    Py_DECREF(keys);
    return ok;
}

static int
emit(Buffer *b, PyObject *value, int depth)
{
    if (depth > MAX_DEPTH) {
        return 0;
    }
    if (PyUnicode_CheckExact(value)) {
        return emit_string(b, value);
    }
    if (value == Py_None) {
        return LITERAL(b, "null");
    }
    if (value == Py_True) {
        return LITERAL(b, "true");
    }
    if (value == Py_False) {
        return LITERAL(b, "false");
    }
    if (PyLong_CheckExact(value) || PyFloat_CheckExact(value)) {
        if (PyFloat_CheckExact(value)) {
            if (!isfinite(PyFloat_AS_DOUBLE(value))) {
                return 0;
            }
        } else {
            int overflow = 0;
            (void)PyLong_AsLongLongAndOverflow(value, &overflow);
            if (overflow || PyErr_Occurred()) {
                return 0;
            }
        }
        PyObject *number = PyObject_Repr(value);
        if (number == NULL) {
            return 0;
        }
        int ok = PyUnicode_IS_ASCII(number) &&
            append(b, (const char *)PyUnicode_1BYTE_DATA(number),
                   (size_t)PyUnicode_GET_LENGTH(number));
        Py_DECREF(number);
        return ok;
    }
    if (PyList_CheckExact(value) || PyTuple_CheckExact(value)) {
        Py_ssize_t count = PySequence_Fast_GET_SIZE(value);
        if (!LITERAL(b, "[")) {
            return 0;
        }
        for (Py_ssize_t i = 0; i < count; ++i) {
            if ((i && !LITERAL(b, ",")) || PySequence_Fast_GET_SIZE(value) != count) {
                return 0;
            }
            PyObject *item = Py_NewRef(PySequence_Fast_GET_ITEM(value, i));
            int ok = emit(b, item, depth + 1);
            Py_DECREF(item);
            if (!ok) {
                return 0;
            }
        }
        return PySequence_Fast_GET_SIZE(value) == count && LITERAL(b, "]");
    }
    if (PyDict_CheckExact(value)) {
        return emit_dict(b, value, depth);
    }
    return 0;
}

static PyObject *
encode(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *value;
    PyObject *newline;
    if (!PyArg_ParseTuple(args, "OO:encode", &value, &newline)) {
        return NULL;
    }
    if (!PyBool_Check(newline)) {
        Py_RETURN_NONE;
    }
    Buffer b;
    b.data = b.local;
    b.used = 0;
    b.capacity = sizeof(b.local);
    b.live_keys = 0;
    int ok = emit(&b, value, 0) && (newline == Py_False || LITERAL(&b, "\n"));
    PyObject *result = NULL;
    if (ok) {
        result = PyBytes_FromStringAndSize(b.data, (Py_ssize_t)b.used);
    } else if (!PyErr_Occurred()) {
        result = Py_NewRef(Py_None);
    }
    if (b.data != b.local) {
        PyMem_Free(b.data);
    }
    return result;
}

static PyMethodDef methods[] = {
    {"encode", encode, METH_VARARGS, "Encode an exact JSON value or return None."},
    {NULL, NULL, 0, NULL}
};

static int
initialize(PyObject *module)
{
    return PyModule_AddIntConstant(module, "API_VERSION", 1);
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, initialize},
    {0, NULL}
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_invarlock_canonical",
    .m_size = 0,
    .m_methods = methods,
    .m_slots = slots,
};

PyMODINIT_FUNC
PyInit__invarlock_canonical(void)
{
    return PyModuleDef_Init(&definition);
}
