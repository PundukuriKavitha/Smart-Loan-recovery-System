import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import uuid     
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')


# Page configuration
st.set_page_config(
    page_title="Smart Loan Recovery System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    /* Hide sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }
    .stApp {
            background: url("data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wCEAAkGBxMSEhUSExMVFRUVFRAVFhAVFRUVFhIVFREWFhUVFRUYHSggGBolHRUVITEhJSkrLi4uFx8zODMsNygtLisBCgoKDg0OGhAQGy0lICUtLS0rLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLf/AABEIAJ0BQQMBIgACEQEDEQH/xAAcAAACAwEBAQEAAAAAAAAAAAAEBQIDBgABBwj/xABHEAABAwIDBAcFBAcHAgcAAAABAAIRAwQSITEFQVFhBhMicYGhwRRCkbHwMlLR4RUjcoKSovEWU2JzssLSBzMkNENUo7Pi/8QAGgEAAgMBAQAAAAAAAAAAAAAAAgMBBAUABv/EAC8RAAICAQQBAgMIAgMAAAAAAAABAhEDBBIhMRNBURQiYQUyQlJxgZHwM7EVweH/2gAMAwEAAhEDEQA/APsVNikQvWBWLPjj3RBsgwqxUkL3EpjLbxI4schaxV+JUVihzZFVo6gK4KXvbKKunIfEF53Nnjkm1ZNFYoSNF77EjKMIpgQfAxycsKLM9WtY3KDck9uKYSO9ZBVWWGWnddoNq0WheBkoOnX3I6i8KY5HPgBIkKUKqo1EB0qt4TpdcBgTwr6b8lGqqC9ZblJSdESdBzaijVr7kJ1qg6ohubVNguaLnPVL1A1FHrFKjQDmRexBV2I5zkLWTsbaZG4W1EDXbBR9UIWqt3S5NyAbDNl7JFVgdjGMvDcB0AEEzziTC3VozA0MZMNAAM5mOPw+Mr59sy+dQqB7dNHN0xBbDZu3Kb8gS072HIj8lt6ecKr1HY3FhG1LUubIzI8+SWbI2sJwHKJ7J1EahaLrWlKNs7Bp1u01xp1BpUA37sQ3qxRYUuKYxqsDwHDVuY7jqPLyS2/qh/ZGYac88i4ZQeQ+fcqNj3dSnU6muAHgEgicNRv3mHfzGokTuXXYZRqYDk2oXPYTpJdL2zxBM9zhwXWMxJbuQO8ose0T2XtGToyI4GNyB9mwidOXoAm7nMzj9YRHZbnEmM+COtbTB23iXwf2aYI0HNBL5izKah0ZbYV+ypUc0giIwOM6iZkfRTm+sw4SR2mDJ33mTEE8icvFIrjYz21C9g96QBzOgWoqOhjQc3EZjgonFbeSjqJKUXuBbSgijSUaeSsNRZ05pIzUDVaaW3TUfc10trvlZGbVfNUQ6BIXL2FyT55nUfVqb1YXLMU9uBp7UjnCNp7apOGT2nlPovUYc8HHtDXwNS9VurhJrrbbBlKrpXmPeqGr1dOoExHRrqirUQnWZKnrysrPqJ/i6GpFtQyotoqVIyUUGI9LpIZPnfIuTZBjFewwqccKi4uIWr44wVoFMLq1Akm0M15XvuaBrXKzs7WRjVIgRmr6VUoPESVcwlVljo4N9pUDdhLbmtCBdcFLnu6RDkNqlzKhiQdInVc6uqksTsCTsLdUVLqyFqV8kFUukUMNlec6GZrqPXpZ7QvevTPCKeQZdeqatdBmsomoiWKiPIe1aiqC4lehWcT2NBptnoaiLShvk8s1S0prZNloVzc5SCRbRunt3ph+mgGjGMxrukeEqq32W9/IcT6cUWdgt+8eZgZ90/mtPTfENfT6liDmGXJZVY3slzTmHtgmmQMnA7jn8wciUBXpMuKLWVQCWupvzBwyx+eukjEI5q/9C025Q53BpcSB+59n4gr32Q02vhrHPOLq2AHIFmECo46iZJPPuV17rLaao861lFhwNDW9nNrJaNcyG969q37HsAD2bs2uxAjkpVK4oPpseSW1Q6H5kNqNAlskyJBJGv2Xcl13a08eJ9IE7q7WB0ftiDHfEZahTtZ1oEN2wdlpAIEdrU75EqpgxGQQfEHzTj2VpHGdHtga78sj4hA3lthGefONfzScsXVsr50ny7/v7FXVu4Kkh2mnM6fHeUNVIE5fDJCPu4M5zx4fHVYuoyYbp2ITxL1ZbfOwnDIJG8aIE1VVVrk7z9ckHVrrM8ab4Fb+Q/rQvUo9qXI/CwrZs65Sq/t8w5o3wQtedl56KwbGB3LS+FlLijQk4uJkaFoSRMpzaUStLQ2U0DRdV2SNW5fJN/4zIlaKypCpuS4tVteg5uoVbCq+XGvuyQ1F1o3NMg1BWyLxp2j2wjQMlbI1qQSDa1TCE8q1VndtNxKdVmSj8otoRVbjmoNryufRVQEKnCW5coUmxrQciHOEJfbuRrBKmh6kA12Fyiy1ITZlAL2tQTMWJXZDQHSZkh7uhvhNra2RNWgIVt6ZTjyCYu5qQCl4qSU/27s/LEPFKba1krMli8T2sr5E3IgxpUy1OLe1AXl1aNIReCbVoW8Yie+FEV114wtKEawnRQoe4tRdhfXK1lVBm2eM11IklH4WPiqGFOpK1/R6whoc7fm1vLc4rP8AR7Z4qP7QlrYJH3joB9bgVuKLc4Oup9G/XNa2i0avyS/YsY4+pZUrBokieA3lRY4zidruA+y3LQc+Z8tFO4pzAPGfRVVzEAGJIH4+vwWoWSy4uAxheQTAmBqVXZ1MbA86uElTcMQcN0R5Kug4U2AOIAzEkgDz3oO2H6F91bNqNwuE5gjkeI5qq1Bb2HZxoeIVxqQJHxUsnROqIEoczAS4fZP2m/dP3x37x48VY9gIg6Hd4KYKhhjL4KCXyZfbNuaZ/wAJza7070hr1Fvdp2grUyzfq08HDTw3eK+c13EEg5ESCOBGoXnftHTbMqkumUM2PayFSql9xWV1R6CuCkY4C4or60rlUuVnahp+jMEq1jFCmrgvQ44rscewuIXq5OOKKtIFLrqzB5Js5DVGqrqMUZLlEpiekMJgq8uXt5QJQkkarAyJ4XtrgckmdWekt5UkplXcClF5S4KlNykwJoWVyhQ1EvtZXezK5jSS5KriythhMrSoCl5pQrrR+aZSCXA+pU5RlOgqbIJi1qu4oLsOyv2QRIQVcEJsxyouQCrbSa4IYgu2gtIKQ0WgFONt1MLSRosh7YQZWPq2t6Fs0jXKq5qZJUzaojPJCXW0huKbCcaIZK7cCUVZ24WfF0cU7lqLJwLQQuhtcrISRa2mEPc2Y+0EVKpfXzw7yQB3nIJ7aaJY+6P08LAY1M+Og+RPimtGtnPP8vRDWwDWhg3DXuyV1u0FpH1qtSMdsFH2LcFSLw+T4z5fkqsc1Gt4Bx8cgPkV1MkFV03frWnkfX81AwD21t4W7yxrQ55zgk4WggQXRqeWXHhKDa1a6qU8dURSLgQMLWguwmCB9qInPTNQcA++7eYNd4IOmTiGtPLJohP+mFXFbD/MZ/8AW+UntNjlSaQuG2ru3IFVuJpGQcGiRHuvZlOmsrS7MvmVmB7DkciNC0jVp5/iobQsBXo9XIBhpDonCQJDh5j95U7F2QbcOHWY8WHLDhAInMZnWfJGlJP6ANxa+o0BUnOVcr1GCeyvnPSuh1dy8DR0PH72Z85X0UrDdPWRWpnjTj4PP4qlr47sN+zE5l8tmXeVRWGSuK5zMljxKyiL1yJ6pcn0yaPvNtfBxyKYscvmnR7amF0LZW21mnXJX9Pro/iY1cq0PJXSl36RbxVdTajeKuS1mJK2zhm4qBSmntGSmFOpIS4aqGX7pxJ7UvvbfKQmaor6IM2JSjyGmZS4qQgXuJKb7YpgCQu2bZYsysT4d79qIlLkTmieC59s6Fr27PbwVNfZ4jJWPg5pEGNr5DMIegJMrRX1jIMpVQsw05JVSToCSG2zq8QCnLHAhZ4NhWsuC3Qq1DUOHEkcOajoQN1XQh2nORQtxcc1MtVFr5TgbaD5BlY7aNIAyNCtDf3W4JDdglUMmVSkJmxVVzXtGzJRtK3zTGjboZZtq4FCxtiibOsaeW75Jo21yQ1xbJcM8rsOmiurtNT2I/rrlg3Al5/dEjzhLqtstJ0MscAfVI+1DG90y8+TR8Vo6STy5Yp/r/BMLckjUYZE/X1oo2rodE79PPRXW9Td9f0VdzThwI7vNbrZoILe2Sl7zheDz5Zao6k+QqrulIQkiXb+wHPJq0syc3U5gyPeafDRIr+9rlnU1QcnB0uaQ/IEZzqM9Ynmtra3LTDcTS77ocJPONeCVdMj/wCHH+Y3j9x6VKKptDYy5SZ1j0opHCHhzIAE/ab5Z+SfUagcA5pBBAIIzBGefdkkt/sGnUpyxrWVA2QW5BxiYcNM+P8ARLuhd4cbqUy1zS8Dg4QDHeD5BSpNOmc0mrRrgpNKgfzhej8UYslKxX/UUR1Lv80f6CPVbMrJ/wDUNk0abuFSP4mO/wCKRqVeKSF5V8jMSxXQqKTldKy8GO3ZXieYV6vZXK54wzQWbhiTulcELNvxNOm/VF0bzJY06lGxKnQ+N0qad3nmUubdKh9aUt47Vk7zU21cA6p3ZXo0lfORdEaEo+22gYmU/TZvH0FvPpTKgIVVYrL7M2ydCj6m0wQtRayMohplt1TDkdZUYASi2uMRTm1fkowzjKdnBQCg9qsBUKjlflVHCi/YkV0MJkJ9eVBKQ3yxNTJKXBDObcAjmqK1cBA1iQgqlYlInle22A2Su7iShnXBPFeuapUqBe4NbEn7zg0fEqjGLnKkrbAdg0yoPCf0+jVU+9S/iJ+TVGp0aeBJqUh3uePm1XY6DUflZG0z7GZpnbU0PdW3VujHTfzpvDwO+Mx4o20zCRPFLftl2iKphVOIzQt3TB0RJah7gwE1RSXJLEtbVbOysi2jSjUNEt3gntHzKzew7QV68ES1oL3DiBo3xPqtRtB1Rva1G/8APzWp9l4nFPI/XhDdPC7kX0HAOE8vxRhaD9ckko3cn6+v6ppSqSNfr6+a1bLdE6TYP1krHkR6fMKkH+qm10riTBgOs7kZGGnL/FTMjxynxCc9JtoU6tsCx4d22ZTmOw/VuoTq9tKdVuF7Q4btxB3wR3LLdINjU6DOsY5xlwbhdBgFrjqAOCS00mOTTaHe1NtU6VKGuDqhaAGtIMGNXHdE95+S7odaHE6qR2Q0sbzOISR3RHjyKvs+jdEQ5xc/IHDk1vwGfmn1MBowjIDIACABG4KUm3bBbSVIIxrmuVJPrkuL+aOwC4rO9O6eK1cd7HU3DxOE/wCryT0FUbYsuuoVae9zHR+0M2+YCGcd0WvoDNXFo+T0yrwULQdOase9ZynGCpFSES7rFyExrlPlHUfQK9EQs7fHC7LRamrSSq7tA4rzmLVN9lSaoSsuoKJa6VRtCyLSFTTe7RaWOskeAUh17NABVLgmVmzEwKqvbqu47R+1NFVpe4Tqm1G7xaLO9TL4G9ajZdjAlRj3+h0Itug20qQm9tWSt4AXUHmclYg5wY1xo0LbhVVqhKGoOVzhKuvJOUSKEt88hLTXLtU6vaSWmhJWQozWR2yJIBqNlB16PJNNot6ulUeIljHuBIkS1pOYkZeISKy6WudrRtzlup1dfP5wtTDpfKrboiOKUuixjUDtq2Jo1APug5AnRwO7uTv9OHAXCjQByiWO+WSym2du1K2OlVFJgwEswtDJe17CO1MgxMZ5+SbDQRxzjJS6YyOmnGpMXbPpkfdnmR6hPzSPViI1+9O7gAEr2dVMfbdu96p6Apy+s3q4dUM7hNY+RZ6q++DRQDZzidMe768c/PimlpWwpbs+rikAuLRGWEtZJ35xLvDxTANWRq68ra+n+jL1X+VjNtYFD3Wa9oNV/VSkdlerDeh1qGio/wB5xAH7LRu8T5J/WbiaQeaRbOuAwFp4yEWzbFMZE/Ura02SEcUY36FzFSihThhpO9pd4QSus9pDdPcp17pk1MJycDHeRqlVGhA1E90jzhFLVYo9yQ3fBds0XtBcMvrJeGoRr6LO+1OZPaO7dGniV4dttGRdl3H5ro6nFLqSOU4e5oWXfEfXFWuqBw7QBHAgHPxHNZQbdpf3jfGfwUanSyi33pPIEj6/BM3x9yd0PdGxFTdCsY9Yj+21Li4c8GXkV63pkzc74tIHkCu8kfcjfD3RtwdVB9QCVj6fShh1f4dqD5BOLa+ZVYYqN75ClTT6Yap9MbU7hpmDxU/a4O/eluzWNBguaeYOv4J1TptEx8URLMf0q2JTawV6TMHaAqMBMdrRwHu55QMswshXyX0/pKJtKvc0/wDyNXyvaNSAsrVwSyqvUU0kD9auSvriuXeETvPr5ugV7SbiWeo3eYzWhsXiF5jLi8aEJ2VbVtgWpKy2zT2+rg5BAEZpumyygiWlYXZPDRCpuqqqfUhU06suzVuM97DT4D9mWgxBzt61NNoiEhtynFCrIVqCaCg0iVRmanQACGubkBdb1t6JSp8jOxxTargEHRqq11dX4uLVg7Sm6bKDLYVtetmhalaVRy7d1k0DbZd+pqwY/V1IOkHAYM7l832dX+9/pe7/AHeq+i3dUFjgRILXAg6EYTIK+cbNY3LL4Omfg4K7oJXGX6j8HqaOnct6pw7f7tOr8xUHyKylywF1V+YDacB5BEPNRjmNMg5uLY7pO7La2NGn1T5MadkvAz4gEulYja1P9Y7A6GhrnPAMyGuB4DIZnPgFc4vsfK3H+P8AYbsyo/XsHT+7Ponr6k083NGe4U+A+670SDZJnR7d24+i0lSymjMuJB5gfE5qZMKK/tFHRhpqVH0m4TDZ1EnOMpz+J3c09PRm4J7Ib3F7Z+AXy26JbcO1ya0xInVwnMRv1yOa0WztoOgRVqjx/ColZNNiyPdO/wBnRVy4N8m7NzR2FXaO01v8QUa1EsMOEHhkfks1e3Ly0HrapEe8DHPPrCFdsV0U8hBLjJJaSTAzMaZRkc+/VVs2nxwhcL/n/wAE5NN447rHLygrkb1GpcIC4vFn5Ois2MGrwuhLae0Aval6OKrJckWSunpHePRVzdJLeV1axxsJRsDrvzVDnKL3KlzloxidsJueotrQqXPXkpu07aMqV0FYbhKmq5lIlLeOJNDOheEaOI7iQnFvtqrH/cd8Z+azAoORVviGqXKLS+VjccqNJX2vUeCHPJB1GgPes9tSviMKdSsQEDUdKCEW5bpOwsk7VFMLlPCuVixNGqxYUwobWLREoK6YgS5Zc4wyiaZobe9k5lFGtKzdOrCubelV5afngm2N6txuQpeZlBi4krjWTsGKpDYRs1ezboQmNS7AGSxtrcHjCMZdTvVvbGwJ2hv7RiKNoXEJCHr3rzxUTgn0DHI0aqldIgVpWZt7khMKN6FWblDgtRmmH3NSAlVW6zVt1cAhLnGTkq88jYTYVc3MMcdwa4mdMhOa+fMrtGjg3WJbMeIYt62hLSDvBHxEL541jCYc2nlOriw+JwrV+ypKSkv0/wCxuK0mx1s29qHLEzPIiKef8wTSnZMc1xLGEwRMMORGetVZm1qHFkT3SZ9Vo7K6cAeySI0Lv/wtNtL1LCTa6FFWi1j24QAJ3Npx5yOK0tNrBQMPAM6Rbxp+1PksZ0kunACGiXOa0S52/X3RlEpps6+LmYHUG5wZaYOmW4qKUldhW1wkJL8tD6mY7TKYnLdXY73Tpln4IvZTMtR41APJOTs5jmvlrwHAD7Qyh2IRNLkEvdSFIiGmJAzcTJ/dHop4S4YKTttocVgBTH2Cd/bY47+Bn4oXZZIxcMo85RNWoTSGY7sNSR8Wj5qmzqZEZa654tN+4BV86uEv76gan/Ezr24ISqtdyjb45FZy6dBWZHHufJkMKfdc1U66PFLH1VZTerPhSJhC2GOqkqmovQ5cV0VyaGPGqBKoQzyi6ma8p20qxA6SQBCJoWbnJzabL5JrRsAFbjhb7Cx6bdyIKdhCvZQhOalEBLqzoSc+JLkjNiUUQDVzsgrWSfdd/CVTVqbvJdDHwVGCVyh2sKPp2dWoexTe7uafmiaexrj+5qfwlC8XPBKixX1JXJz+iq39zU/gK5d4QtrNrW2B1mpjmAhj0NZPaqkDgAFp6jokcJ4Z5nNeU7cETKKOjxx4SLHix90Z3+xtIf8Aqv8A5VIdDaMf92p8AnzqY3EjLjllyV1Oj/iO5F8PD8pPix+whpdDKAzNR/wAVx6H0N76ibvJmAdeMn1Ui9w3j4HPzUrDjXoT416ClvROiPeqKyj0XojfU7yjKe0JqYMP70926OaYCk86OHcWk/7gpWHG/wAKBljj6oV/2cpcX+a53Rinue4eaaikQZ7M8Q0j/cUQKTo+0P4fzRrT4/WIqWOHsJWdGmj33HlorDsBoGp+Kbtbkq6hgeOi74bD+VHKC6FR2U3fJ5DP5IV1Cmz3X9+B8fGEzrVgGklrTu0/GVS22puzwMyJiWNPoh8OH8i/gZ412A9dSDXamGuJnFwXzCpUb96lvmXP/JfVL3ZlJ0OLTMQC1xbHMAZA84SZ/Qui4yDE8Zd54gmRjCP3Ul+iJSrsy9s6T7gz0/Wj5Oj4J5aVCAYIzG7rPR4SzaVqLd+HN0cy0akaZ8ETsy+DiRhj96fKELi30OUo+tmW6UhwqUnTAFUZ5jVrhrJ4pps6o6NT4nF/qIQvS23xS0QCMLg6Ac2md0KrZdcCJbPcXD1Qu4x5CTUpcGqYSaZz+HVjdyM+ST1mdpsz9oHUzodBLfmmVC8bhjAf43ZKm2tG1ajWHIE8ATkJ1MpammxjVLoOr3EUw3tHUxLoHwruHkE16J7Ma+m6pVpntOhs6YWjXM8SfgoN6OtcB245tp0gfjhzTXZOyHUm4W1nOz1eAdNwAgAZ6AJsY32IySTjRZU6O251p/zZfNd/Zm0327D35+qMNuB2jmY+60ekomm6B9cAfVMjjgvRFZxXoJanQ6xJ/wDLtHgY8lF3Quz/APbtPc4ifNObh5aJ10yzHnKB9qPDjvPopcYLtEqN9ALehVpM9TA4YyfJW1uitnEdSw+JB+KLqSIMkzxLoHhKuo1SchlzUrHD2JtoEobBtKYGGkzwAd5wiGWFuRAps4xhClWDhHaBmfdjQTxUeqOhOeeYlvyKmkvQ67PXWNEZ9XTHOI9FJtGnuDPAAoSpSIP2iZPP8UPSrS8sgZHIkKLCXQwLaf8AhHgPwUHspn3WkcY/JDvou+82cvdP/JBPunNcM9SRq7LzQyCXI6ZhgYRly0UHNbuY0nmB6hRo2xicR8MvOZV3s+f2neXqCiXKIdI8BO4gcoHovA9+8t/m/Be1LacsR5zBnyV1GwA945qeSOCPWHl/N/xXKz2RvPy/BeoqYNo//9k=");
            background-size: cover;
            background-attachment: fixed;
            background-position: center;
            
        }

    div[data-testid="stNumberInput"] label p,
    div[data-testid="stSelectbox"] label p,
    div[data-testid="stTextInput"] label p,
    div[data-testid="stSlider"] label p {
        font-size: 20px !important;   /* adjust size */
        font-weight: 600 !important;
        color: black !important;
    }
    /* 🔹 Increase font size of tab titles */
    button[data-testid="stTab"] div p {
        font-size: 24px !important;   /* adjust size */
        font-weight: 800 !important;  /* make bold */
        color: black !important;      /* force black */
    }
    

    .main-header {
        font-size: 4rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: black;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .risk-high {
        background: linear-gradient(135deg, #ff6b6b, #ee5a52);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #feca57, #ff9ff3);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #48cab2, #a8e6cf);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    
    .stTab {
        font-size: 2rem;
        font-weight: bold;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: black;
        margin: 1rem 0;
        box-shadow: 0 10px 20px rgba(0,0,0,0.8);
    }
    
    .strategy-box {
        background: linear-gradient(135deg, #2c3e50, #3498db);
        padding: 1rem;
        border-radius: 10px;
        color:balck;
        margin: 1rem 0;
        border-left: 50px solid #3498db;
    }
    
    
    .feature-section {
         background: rgba(0, 0, 0, 0.1);
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid black;
    }
    
    
</style>
""", unsafe_allow_html=True)

# Expected Features for ML Model (exactly 23 features)
EXPECTED_FEATURES = [
    'Age', 'Gender', 'Employment_Type', 'Monthly_Income', 'Num_Dependents',
    'Loan_Amount', 'Loan_Tenure', 'Interest_Rate', 'Loan_Type', 'Collateral_Value',
    'Outstanding_Loan_Amount', 'Monthly_EMI', 'Payment_History', 'Num_Missed_Payments',
    'Days_Past_Due', 'Recovery_Status', 'Collection_Attempts', 'Collection_Method',
    'Legal_Action_Taken', 'debt_to_income_ratio', 'miss_rate', 'collateral_to_loan_ratio',
    'emi_to_income_ratio'
]

# Load ML Models
@st.cache_resource
def load_models():
    try:
        xgb_model = joblib.load("xgb_loan_recovery_model.pkl")
        scaler = joblib.load("scaler.pkl")
        segmentation_model = joblib.load("customer_segmentation_model.pkl")
        return xgb_model, scaler, segmentation_model, True
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        return None, None, None, False

# Initialize session state
def init_session_state():
    if "applications" not in st.session_state:
        st.session_state.applications = []
    if "predictions" not in st.session_state:
        st.session_state.predictions = []

# Calculate derived features
def calculate_derived_features(data):
    """Calculate derived features for ML model"""
    derived_data = data.copy()
    
    # Calculate derived ratios
    derived_data['debt_to_income_ratio'] = derived_data['Outstanding_Loan_Amount'] / max(derived_data['Monthly_Income'], 1)
    derived_data['miss_rate'] = derived_data['Num_Missed_Payments'] / max(derived_data['Loan_Tenure'], 1)
    derived_data['collateral_to_loan_ratio'] = derived_data['Collateral_Value'] / max(derived_data['Loan_Amount'], 1)
    derived_data['emi_to_income_ratio'] = derived_data['Monthly_EMI'] / max(derived_data['Monthly_Income'], 1)
    
    return derived_data

# Encode categorical features
def encode_categorical_features(df):
    """Encode categorical features for ML prediction"""
    df_encoded = df.copy()
    
    # Encode categorical variables
    if 'Gender' in df_encoded.columns:
        df_encoded['Gender'] = df_encoded['Gender'].map({'Male': 1, 'Female': 0}).fillna(0)
    
    if 'Employment_Type' in df_encoded.columns:
        df_encoded['Employment_Type'] = df_encoded['Employment_Type'].map({
            'Salaried': 2, 'Self-Employed': 1, 'Unemployed': 0
        }).fillna(1)
    
    if 'Loan_Type' in df_encoded.columns:
        df_encoded['Loan_Type'] = df_encoded['Loan_Type'].map({
            'Personal': 0, 'Home': 1, 'Car': 2, 'Education': 3
        }).fillna(0)
    
    if 'Recovery_Status' in df_encoded.columns:
        df_encoded['Recovery_Status'] = df_encoded['Recovery_Status'].map({
            'Ongoing': 1, 'Completed': 2, 'Default': 0
        }).fillna(1)
    
    if 'Collection_Method' in df_encoded.columns:
        df_encoded['Collection_Method'] = df_encoded['Collection_Method'].map({
            'Phone': 0, 'Visit': 1, 'Email': 2
        }).fillna(0)
    
    if 'Legal_Action_Taken' in df_encoded.columns:
        df_encoded['Legal_Action_Taken'] = df_encoded['Legal_Action_Taken'].map({
            'Yes': 1, 'No': 0
        }).fillna(0)
    
    # Ensure all expected features are present
    for feature in EXPECTED_FEATURES:
        if feature not in df_encoded.columns:
            df_encoded[feature] = 0
    
    # Reorder columns to match training data
    df_encoded = df_encoded.reindex(columns=EXPECTED_FEATURES, fill_value=0)
    return df_encoded

# Get recovery strategy
def get_recovery_strategy(risk_level, risk_score, customer_data):
    """Generate recovery strategy based on risk assessment"""
    if risk_level == "Low Risk":
        return "✅ Standard follow-up: Send automated payment reminders and maintain regular contact."
    elif risk_level == "Medium Risk":
        return "⚠️ Enhanced monitoring: Increase contact frequency, offer payment restructuring options, and consider incentives."
    else:  # High Risk
        if customer_data.get('Collateral_Value', 0) > customer_data.get('Outstanding_Loan_Amount', 0):
            return "🚨 Priority action: Initiate collateral evaluation and consider legal proceedings if necessary."
        else:
            return "🚨 Intensive recovery: Deploy specialized recovery team, negotiate payment plans, and escalate to legal if needed."

# Main application
def main():
    # Load models
    xgb_model, scaler, segmentation_model, models_loaded = load_models()
    
    # Initialize session state
    init_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Smart Loan Recovery System</h1>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style='text-align: center; font-size: 2rem; color: black; margin-bottom: 2rem;'>
            AI-Powered Risk Assessment & Recovery Strategy Platform
        </div>
        """, 
        unsafe_allow_html=True
    )
    

    # Create tabs
    tab1, tab2, tab3= st.tabs(["🎯 Risk Assessment", "📊 Dashboard", "📋 Applications"])
    
    # Tab 1: Risk Assessment
    with tab1:
        st.header("🎯 Loan Risk Assessment")
        st.markdown("Enter customer and loan details to assess default risk and generate recovery strategy.")
        
        with st.form("risk_assessment_form"):
            # Personal Information Section
            st.markdown('<div class="feature-section">', unsafe_allow_html=True)
            st.subheader("👤 Personal Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30)
                gender = st.selectbox("Gender", ["Male", "Female"])
                employment_type = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Unemployed"])
            
            with col2:
                monthly_income = st.number_input("Monthly Income ($)", min_value=0.0, value=5000.0, step=100.0)
                num_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=1)
            
            with col3:
                monthly_emi = st.number_input("Monthly EMI ($)", min_value=0.0, value=2000.0, step=50.0)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Loan Information Section
            st.markdown('<div class="feature-section">', unsafe_allow_html=True)
            st.subheader("💰 Loan Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                loan_amount = st.number_input("Loan Amount ($)", min_value=0.0, value=20000.0, step=1000.0)
                loan_tenure = st.number_input("Loan Tenure (Months)", min_value=1, max_value=360, value=36)
                interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=50.0, value=10.0, step=0.1)
            
            with col2:
                loan_type = st.selectbox("Loan Type", ["Personal", "Home", "Car", "Education"])
                outstanding_amount = st.number_input("Outstanding Loan Amount ($)", min_value=0.0, value=5000.0, step=100.0)
                collateral_value = st.number_input("Collateral Value ($)", min_value=0.0, value=50000.0, step=1000.0)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Recovery Information Section
            st.markdown('<div class="feature-section">', unsafe_allow_html=True)
            st.subheader("🔄 Recovery Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                payment_history = st.slider("Payment History Score", 0.0, 1.0, 0.8, step=0.1)
                num_missed_payments = st.number_input("Number of Missed Payments", min_value=0, max_value=50, value=1)
                days_past_due = st.number_input("Days Past Due", min_value=0, max_value=365, value=5)
            
            with col2:
                recovery_status = st.selectbox("Recovery Status", ["Ongoing", "Completed", "Default"])
                collection_attempts = st.number_input("Collection Attempts", min_value=0, max_value=50, value=2)
                collection_method = st.selectbox("Collection Method", ["Phone", "Visit", "Email"])
            
            with col3:
                legal_action = st.selectbox("Legal Action Taken", ["Yes", "No"])
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Submit button
            submitted = st.form_submit_button("🎯 Assess Risk & Generate Strategy", use_container_width=True)
            
            if submitted and models_loaded and xgb_model is not None:
                # Prepare data
                input_data = {
                    'Age': age,
                    'Gender': gender,
                    'Employment_Type': employment_type,
                    'Monthly_Income': monthly_income,
                    'Num_Dependents': num_dependents,
                    'Loan_Amount': loan_amount,
                    'Loan_Tenure': loan_tenure,
                    'Interest_Rate': interest_rate,
                    'Loan_Type': loan_type,
                    'Collateral_Value': collateral_value,
                    'Outstanding_Loan_Amount': outstanding_amount,
                    'Monthly_EMI': monthly_emi,
                    'Payment_History': payment_history,
                    'Num_Missed_Payments': num_missed_payments,
                    'Days_Past_Due': days_past_due,
                    'Recovery_Status': recovery_status,
                    'Collection_Attempts': collection_attempts,
                    'Collection_Method': collection_method,
                    'Legal_Action_Taken': legal_action
                }
                
                # Calculate derived features
                processed_data = calculate_derived_features(input_data)
                
                # Create DataFrame and encode
                df = pd.DataFrame([processed_data])
                df_encoded = encode_categorical_features(df)
                
                try:
                    # Make prediction
                    risk_prob = xgb_model.predict_proba(df_encoded)[0][1]
                    risk_score = float(risk_prob * 100)
                    
                    # Determine risk level
                    if risk_score < 33:
                        risk_level = "Low Risk"
                        risk_class = "risk-low"
                    elif risk_score < 66:
                        risk_level = "Medium Risk"
                        risk_class = "risk-medium"
                    else:
                        risk_level = "High Risk"
                        risk_class = "risk-high"
                    
                    recovery_probability = max(0, 100 - risk_score)
                    recommended_strategy = get_recovery_strategy(risk_level, risk_score, processed_data)
                    
                    # Store application
                    application_id = str(uuid.uuid4())
                    application_data = {
                        "id": application_id,
                        "timestamp": datetime.now(),
                        "risk_score": risk_score,
                        "risk_level": risk_level,
                        "recovery_probability": recovery_probability,
                        "strategy": recommended_strategy,
                        **input_data
                    }
                    
                    st.session_state.applications.append(application_data)
                    
                    # Display results
                    st.markdown(
                        f"""
                        <div class="prediction-card">
                            <h3>🎯 Risk Assessment Results</h3>
                            <div style="display: flex; justify-content: space-between; align-items: center; margin: 1rem 0;">
                                <div>
                                    <div class="{risk_class}" style="display: inline-block; margin-right: 1rem;">
                                        {risk_level}
                                    </div>
                                    <strong>Risk Score: {risk_score:.2f}%</strong>
                                </div>
                                <div style="text-align: right;">
                                    <div>Recovery Probability</div>
                                    <div style="font-size: 1.5rem; font-weight: bold; color: #4CAF50;">
                                        {recovery_probability:.2f}%
                                    </div>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    # Progress bar for risk score
                    progress_color = "#ff6b6b" if risk_score > 66 else "#feca57" if risk_score > 33 else "#48cab2"
                    st.progress(risk_score / 100)
                    
                    # Strategy recommendation
                    st.markdown(
                        f"""
                        <div class="strategy-box">
                            <h4>💡 Recommended Recovery Strategy</h4>
                            <p>{recommended_strategy}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    st.success(f"✅ Application {application_id[:8]} processed successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error making prediction: {str(e)}")
            
            elif submitted:
                st.error("❌ ML models not available. Cannot make prediction.")
    
    # Tab 2: Dashboard
    with tab2:
        st.header("📊 Dashboard & Analytics")
        
        if st.session_state.applications:
            applications_df = pd.DataFrame(st.session_state.applications)
            
            # Key Metrics
            st.subheader("📈 Key Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            total_applications = len(applications_df)
            high_risk_count = len(applications_df[applications_df['risk_level'] == 'High Risk'])
            medium_risk_count = len(applications_df[applications_df['risk_level'] == 'Medium Risk'])
            low_risk_count = len(applications_df[applications_df['risk_level'] == 'Low Risk'])
            avg_risk_score = applications_df['risk_score'].mean()
            total_loan_amount = applications_df['Loan_Amount'].sum()
            avg_recovery_prob = applications_df['recovery_probability'].mean()
            
            with col1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{total_applications}</h3>
                        <p>Total Applications</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{high_risk_count}</h3>
                        <p>High Risk Cases</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col3:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{avg_risk_score:.1f}%</h3>
                        <p>Avg Risk Score</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col4:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>${total_loan_amount:,.0f}</h3>
                        <p>Total Loan Amount</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            st.markdown("---")
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Risk Distribution Pie Chart
                risk_counts = applications_df['risk_level'].value_counts()
                fig_pie = px.pie(
                    values=risk_counts.values,
                    names=risk_counts.index,
                    title="Risk Level Distribution",
                    color_discrete_map={
                        'Low Risk': '#48cab2',
                        'Medium Risk': '#feca57',
                        'High Risk': '#ff6b6b'
                    }
                )
                fig_pie.update_layout(height=400)
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                # Risk Score Distribution Histogram
                fig_hist = px.histogram(
                    applications_df,
                    x='risk_score',
                    nbins=20,
                    title="Risk Score Distribution",
                    color_discrete_sequence=['#667eea']
                )
                fig_hist.update_layout(height=400)
                st.plotly_chart(fig_hist, use_container_width=True)
            
            # Additional Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Loan Amount vs Risk Score Scatter
                fig_scatter = px.scatter(
                    applications_df,
                    x='Loan_Amount',
                    y='risk_score',
                    color='risk_level',
                    size='recovery_probability',
                    title="Loan Amount vs Risk Score",
                    color_discrete_map={
                        'Low Risk': '#48cab2',
                        'Medium Risk': '#feca57',
                        'High Risk': '#ff6b6b'
                    }
                )
                fig_scatter.update_layout(height=400)
                st.plotly_chart(fig_scatter, use_container_width=True)
            
            with col2:
                # Recovery Probability by Employment Type
                fig_box = px.box(
                    applications_df,
                    x='Employment_Type',
                    y='recovery_probability',
                    color='Employment_Type',
                    title="Recovery Probability by Employment Type"
                )
                fig_box.update_layout(height=400)
                st.plotly_chart(fig_box, use_container_width=True)
            
        else:
            st.info("📝 No applications submitted yet. Go to the Risk Assessment tab to create your first assessment!")
    
    # Tab 3: Applications
    with tab3:
        st.header("📋 All Applications")
        
        if st.session_state.applications:
            applications_df = pd.DataFrame(st.session_state.applications)
            
            # Search and filter options
            col1, col2, col3 = st.columns(3)
            
            with col1:
                risk_filter = st.multiselect(
                    "Filter by Risk Level",
                    options=applications_df['risk_level'].unique(),
                    default=applications_df['risk_level'].unique()
                )
            
            with col2:
                employment_filter = st.multiselect(
                    "Filter by Employment Type",
                    options=applications_df['Employment_Type'].unique(),
                    default=applications_df['Employment_Type'].unique()
                )
            
            with col3:
                loan_type_filter = st.multiselect(
                    "Filter by Loan Type",
                    options=applications_df['Loan_Type'].unique(),
                    default=applications_df['Loan_Type'].unique()
                )
            
            # Apply filters
            filtered_df = applications_df[
                (applications_df['risk_level'].isin(risk_filter)) &
                (applications_df['Employment_Type'].isin(employment_filter)) &
                (applications_df['Loan_Type'].isin(loan_type_filter))
            ]
            
            st.subheader(f"📊 Showing {len(filtered_df)} of {len(applications_df)} applications")
            
            # Display applications
            for idx, app in filtered_df.iterrows():
                with st.expander(f"Application {app['id'][:8]} - {app['risk_level']} ({app['risk_score']:.1f}%)"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.write("**Personal Info:**")
                        st.write(f"Age: {app['Age']}")
                        st.write(f"Gender: {app['Gender']}")
                        st.write(f"Employment: {app['Employment_Type']}")
                        st.write(f"Income: ${app['Monthly_Income']:,.0f}")
                        st.write(f"Dependents: {app['Num_Dependents']}")
                    
                    with col2:
                        st.write("**Loan Details:**")
                        st.write(f"Loan Amount: ${app['Loan_Amount']:,.0f}")
                        st.write(f"Loan Type: {app['Loan_Type']}")
                        st.write(f"Tenure: {app['Loan_Tenure']} months")
                        st.write(f"Interest Rate: {app['Interest_Rate']}%")
                        st.write(f"Monthly EMI: ${app['Monthly_EMI']:,.0f}")
                    
                    with col3:
                        st.write("**Risk Assessment:**")
                        risk_color = "#ff6b6b" if app['risk_level'] == "High Risk" else "#feca57" if app['risk_level'] == "Medium Risk" else "#48cab2"
                        st.markdown(f"<div style='background:{risk_color}; padding:0.5rem; border-radius:5px; color:white; text-align:center; font-weight:bold;'>{app['risk_level']}</div>", unsafe_allow_html=True)
                        st.write(f"Risk Score: {app['risk_score']:.2f}%")
                        st.write(f"Recovery Probability: {app['recovery_probability']:.2f}%")
                        st.write(f"Missed Payments: {app['Num_Missed_Payments']}")
                    
                    st.markdown("**Recovery Strategy:**")
                    st.info(app['strategy'])
            
            # Export functionality
            if st.button("📥 Export Applications to CSV"):
                csv = filtered_df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"loan_applications_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        else:
            st.info("📝 No applications found. Create your first risk assessment in the Risk Assessment tab!")
    
   

    
    if st.session_state.applications:
        applications_df = pd.DataFrame(st.session_state.applications)
        high_risk = len(applications_df[applications_df['risk_level'] == 'High Risk'])
        st.sidebar.metric("High Risk Cases", high_risk)
        
        avg_risk = applications_df['risk_score'].mean()
        st.sidebar.metric("Avg Risk Score", f"{avg_risk:.1f}%")
    
    st.sidebar.markdown("---")
    
   
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: black; padding: 2rem;'>
            <p>Smart Loan Recovery System v1.0 | Powered by XGBoost & Streamlit</p>
            <p>🧠 AI-Powered Risk Assessment | 📊 Real-time Analytics | 💡 Smart Recovery Strategies</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()