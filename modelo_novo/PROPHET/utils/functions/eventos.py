"""
Calendário de eventos comerciais usados como variável exógena.

Black Friday: a sexta-feira seguinte à quarta quinta-feira de novembro.
A janela marcada vai de sexta a segunda-feira (Cyber Monday), porque a alta de
acessos se mantém no fim de semana e volta forte na segunda.
"""
import pandas as pd

DIAS_APOS_BLACK_FRIDAY = 3  # sábado, domingo e segunda


def data_black_friday(ano):
    """Retorna a data da Black Friday do ano."""
    primeiro_nov = pd.Timestamp(year=ano, month=11, day=1)
    # weekday: segunda = 0 ... quinta = 3
    primeira_quinta = primeiro_nov + pd.Timedelta(days=(3 - primeiro_nov.weekday()) % 7)
    quarta_quinta = primeira_quinta + pd.Timedelta(weeks=3)
    return quarta_quinta + pd.Timedelta(days=1)


def datas_black_friday(ano_inicio=2022, ano_fim=2030):
    """Todas as datas marcadas como Black Friday (sexta a segunda) no intervalo de anos."""
    datas = []
    for ano in range(ano_inicio, ano_fim + 1):
        sexta = data_black_friday(ano)
        datas.extend(sexta + pd.Timedelta(days=d) for d in range(DIAS_APOS_BLACK_FRIDAY + 1))
    return pd.DatetimeIndex(datas)


def flag_black_friday(datas):
    """Recebe datas e devolve 1 quando a data cai na janela da Black Friday, 0 caso contrário."""
    datas = pd.to_datetime(pd.Series(datas)).dt.normalize()
    return datas.isin(datas_black_friday()).astype(int).values
