import time
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options


def build_driver_with_proxy():
    chrome_options = Options()
    chrome_options.binary_location = "/usr/bin/chromium"

    chrome_options.add_argument("--proxy-server=http://127.0.0.1:8080")
    chrome_options.add_argument("--ignore-certificate-errors")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")

    service = Service("/usr/bin/chromedriver")
    driver = webdriver.Chrome(service=service, options=chrome_options)

    return driver


def main():
    driver = build_driver_with_proxy()

    urls = [
        "https://google.com",
        "https://browserleaks.com/canvas",
        "https://browserleaks.com/webgl"
    ]

    for url in urls:
        print("Opening:", url)
        driver.get(url)
        time.sleep(6)

    driver.quit()


if __name__ == "__main__":
    main()
