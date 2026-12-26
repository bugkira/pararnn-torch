# Код к проекту

Это код ко второй части курсового проекта Efficient NN. В докладе параллельный счёт ячейки sLSTM сравнивается с FlashRNN.

Ветка `paraslstm/ultra_mathed` содержит текущий код. Ядро по умолчанию считает траекторию сразу по всей длине последовательности. Исходники лежат в `src/`, документация библиотеки собрана в `docs/`.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Снимок ParaSLSTM v1.4 лежит в ветке `paraslstm/optimized`.
