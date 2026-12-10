"""Веб-интерфейс агента подбора ОКПД2. Запуск: streamlit run app.py"""
from __future__ import annotations

import os

import streamlit as st

from okpd2_agent.agent import Agent, Result
from okpd2_agent.config import NO_KEY_MESSAGE, api_key
from okpd2_agent.data_loader import DataError
from okpd2_agent.ranking import ModelError
from okpd2_agent.render import to_markdown
from okpd2_agent.retrieval import TnvedFormatError, clean_tnved

st.set_page_config(page_title="Подбор ОКПД2", layout="wide")
st.title("Подбор кодов ОКПД2")


@st.cache_resource(show_spinner="Загрузка справочников…")
def get_agent() -> Agent:
    return Agent()


try:
    agent = get_agent()
except DataError as e:
    st.error(f"Не найдены файлы данных: {e}")
    st.stop()
except ValueError as e:
    st.error(f"Ошибка в settings.toml: {e}")
    st.stop()

if not api_key():
    st.error(NO_KEY_MESSAGE)

ss = st.session_state
ss.setdefault("result", None)
ss.setdefault("confirm_state", None)  # None | "yes" | "no"
ss.setdefault("message", "")

description = st.text_area("Описание продукции *", height=100,
                           placeholder="Например: гидроцилиндр двустороннего действия для экскаватора")
tnved_raw = st.text_input("Код ТН ВЭД (необязательно)", placeholder="8412 21 000 0")
tnved_error = ""
tnved = None
if tnved_raw.strip():
    if any(not (ch.isdigit() or ch.isspace()) for ch in tnved_raw):
        tnved_error = "Допустимы только цифры и пробелы"
    else:
        try:
            tnved = clean_tnved(tnved_raw)
        except TnvedFormatError as e:
            tnved_error = str(e)
if tnved_error:
    st.caption(f":red[{tnved_error}]")


def run(clarification: str | None = None) -> None:
    try:
        with st.spinner("Подбор кодов…"):
            ss.result = agent.find(description, tnved, clarification=clarification)
        ss.confirm_state = None
        ss.message = ""
    except TnvedFormatError as e:
        st.error(str(e))
    except ModelError as e:
        st.error(str(e))
    except (DataError, ValueError) as e:
        st.error(f"Ошибка: {e}")


if st.button("Подобрать", type="primary", disabled=not description.strip() or bool(tnved_error)):
    run()

res: Result | None = ss.result
if res:
    st.markdown(to_markdown(res.rows, res.remark))
    st.caption(f"Сценарий {res.scenario} · модель {res.model} · {res.elapsed:.1f} с")

    if res.assumption:
        st.markdown(res.assumption.text)
        if ss.confirm_state is None:
            c1, c2, _ = st.columns([1, 1, 8])
            if c1.button("Да"):
                try:
                    agent.confirm(res, True)
                    ss.confirm_state = "yes"
                    ss.message = f"Записано в словарь: «{res.assumption.term}» = «{res.assumption.meaning}»."
                except ValueError as e:
                    st.error(str(e))
                st.rerun()
            if c2.button("Нет"):
                agent.confirm(res, False)
                ss.confirm_state = "no"
                st.rerun()
        elif ss.confirm_state == "no":
            clar = st.text_input(f"Уточните, что означает «{res.assumption.term}»")
            if st.button("Подобрать заново", disabled=not clar.strip()):
                run(clarification=clar)
                st.rerun()
    if ss.message:
        st.success(ss.message)
