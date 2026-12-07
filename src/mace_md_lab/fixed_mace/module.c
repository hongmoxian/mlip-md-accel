#include <Python.h>
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_neighbors", NULL, -1, NULL};
PyMODINIT_FUNC PyInit__neighbors(void) { return PyModule_Create(&module); }
