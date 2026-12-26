# Код к проекту

Это код ко второй части курсового проекта Efficient NN. В докладе параллельный счёт ячейки sLSTM сравнивается с FlashRNN.

Ветка `paraslstm/optimized` содержит снимок ParaSLSTM v1.4. Исходники лежат в `src/`, документация библиотеки собрана в `docs/`.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Текущий вариант того же кода лежит в ветке `paraslstm/ultra_mathed`.
