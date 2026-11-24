/*
  Arduino Due - 4CH Ultrasonic TDOA Acquisition

  HC-SR04 TRIG : D34 (PC2)
  HC-SR04 ECHO : 연결하지 않음

  ADC : CH0 ~ CH3
  ADC Trigger : TC0 TIOA0
  Sampling : 200kHz / channel
  Buffer : 5000 x 4 x 2 = 40000 bytes

  Programming Port (Serial) : Debug
  Native USB (SerialUSB)    : Binary Data
*/

#include <Arduino.h>

#define PIO_TRIG PIO_PC2

#define DWT_CTRL   (*((volatile uint32_t*)0xE0001000UL))
#define DWT_CYCCNT (*((volatile uint32_t*)0xE0001004UL))

const uint16_t SAMPLE_COUNT = 5000;
const uint8_t CHANNEL_COUNT = 4;

const uint32_t TOTAL_SAMPLES =
    SAMPLE_COUNT * CHANNEL_COUNT;

const uint32_t FRAME_PERIOD_US = 200000; // 5Hz

uint32_t MicroCycle;
uint32_t frame_id = 0;

// 40KB DMA Buffer
alignas(4) uint16_t dma_buffer[TOTAL_SAMPLES];


// ========================================
// Frame Header
// ========================================

struct __attribute__((packed)) FrameHeader
{
    char magic[4];
    uint32_t frame_id;
    uint16_t sample_count;
    uint8_t channel_count;
    uint8_t flags;
    uint32_t payload_bytes;
};

static_assert(sizeof(FrameHeader) == 16,
              "Header size must be 16 bytes");


// ========================================
// USB Transmission
// ========================================

bool send_usb(const uint8_t* data, size_t length)
{
    size_t sent = 0;

    while (sent < length)
    {
        size_t chunk = length - sent;

        if (chunk > 512)
            chunk = 512;

        size_t written =
            SerialUSB.write(data + sent, chunk);

        if (written == 0)
            return false;

        sent += written;
    }

    return true;
}


// ========================================
// DWT
// ========================================

void DWT_Init()
{
    MicroCycle = SystemCoreClock / 1000000UL;

    CoreDebug->DEMCR |=
        CoreDebug_DEMCR_TRCENA_Msk;

    DWT_CYCCNT = 0;
    DWT_CTRL |= 1;
}


// ========================================
// TRIG GPIO
// ========================================

void configure_PIOC()
{
    pmc_enable_periph_clk(ID_PIOC);

    PIOC->PIO_PER = PIO_TRIG;
    PIOC->PIO_OER = PIO_TRIG;
    PIOC->PIO_CODR = PIO_TRIG;
}


// ========================================
// ADC
// ========================================

void configure_adc()
{
    pmc_enable_periph_clk(ID_ADC);

    adc_disable_all_channel(ADC);

    adc_init(
        ADC,
        SystemCoreClock,
        21000000UL,
        ADC_STARTUP_FAST
    );

    adc_configure_timing(
        ADC,
        0,
        ADC_SETTLING_TIME_3,
        1
    );

    adc_set_bias_current(ADC, 1);
    adc_set_resolution(ADC, ADC_12_BITS);

    adc_enable_channel(ADC, ADC_CHANNEL_0);
    adc_enable_channel(ADC, ADC_CHANNEL_1);
    adc_enable_channel(ADC, ADC_CHANNEL_2);
    adc_enable_channel(ADC, ADC_CHANNEL_3);

    ADC->ADC_MR &= ~ADC_MR_FREERUN;

    ADC->ADC_MR =
        (ADC->ADC_MR & ~ADC_MR_TRGSEL_Msk)
        | ADC_MR_TRGEN_EN
        | ADC_MR_TRGSEL_ADC_TRIG1;
}


// ========================================
// TC0 - 200kHz Trigger
// ========================================

void configure_timer_counter()
{
    pmc_enable_periph_clk(ID_TC0);
    pmc_enable_periph_clk(ID_PIOB);

    // PB25 -> Peripheral B (TIOA0)
    PIOB->PIO_PDR = PIO_PB25;
    PIOB->PIO_ABSR |= PIO_PB25;

    TC0->TC_CHANNEL[0].TC_CCR =
        TC_CCR_CLKDIS;

    TC0->TC_CHANNEL[0].TC_IDR =
        0xFFFFFFFF;

    TC0->TC_CHANNEL[0].TC_CMR =
        TC_CMR_TCCLKS_TIMER_CLOCK1 |
        TC_CMR_WAVE |
        TC_CMR_WAVSEL_UP_RC |
        TC_CMR_ACPA_CLEAR |
        TC_CMR_ACPC_SET;

    // 42MHz / 210 = 200kHz
    TC0->TC_CHANNEL[0].TC_RC = 210;
    TC0->TC_CHANNEL[0].TC_RA = 105;
}


// ========================================
// PDC
// ========================================

void configure_pdc()
{
    ADC->ADC_PTCR = ADC_PTCR_RXTDIS;

    // 기본 채널 순서
    ADC->ADC_MR &= ~ADC_MR_USEQ;

    // 채널 TAG 포함
    ADC->ADC_EMR |= ADC_EMR_TAG;

    ADC->ADC_RPR = (uint32_t)dma_buffer;
    ADC->ADC_RCR = TOTAL_SAMPLES;

    ADC->ADC_RNPR = 0;
    ADC->ADC_RNCR = 0;

    ADC->ADC_PTCR = ADC_PTCR_RXTEN;
}


// ========================================
// SETUP
// ========================================

void setup()
{
    Serial.begin(115200);
    SerialUSB.begin(115200);

    DWT_Init();

    configure_PIOC();
    configure_adc();
    configure_timer_counter();

    pinMode(LED_BUILTIN, OUTPUT);

    digitalWrite(LED_BUILTIN, HIGH);
    delay(500);
    digitalWrite(LED_BUILTIN, LOW);

    delay(200);

    Serial.println("TDOA System Ready");
}


// ========================================
// LOOP
// ========================================

void loop()
{
    uint32_t loop_start = DWT_CYCCNT;

    // 1. Timer 정지
    TC0->TC_CHANNEL[0].TC_CCR =
        TC_CCR_CLKDIS;

    // 2. ADC 상태 정리
    (void)ADC->ADC_LCDR;
    (void)ADC->ADC_OVER;
    (void)ADC->ADC_ISR;

    // 3. PDC 버퍼 설정
    configure_pdc();

    // 4. 초음파 송신
    PIOC->PIO_SODR = PIO_TRIG;

    delayMicroseconds(10);

    PIOC->PIO_CODR = PIO_TRIG;

    // 5. TC0 시작
    TC0->TC_CHANNEL[0].TC_CCR =
        TC_CCR_CLKEN | TC_CCR_SWTRG;

    uint32_t start_cycles = DWT_CYCCNT;

    bool timeout = false;

    // 6. PDC 수집 완료 대기
    while (ADC->ADC_RCR != 0)
    {
        if ((uint32_t)(DWT_CYCCNT - start_cycles)
            > SystemCoreClock / 10)
        {
            timeout = true;
            break;
        }
    }

    uint32_t capture_cycles =
        DWT_CYCCNT - start_cycles;

    // 7. Timer / PDC 정지
    TC0->TC_CHANNEL[0].TC_CCR =
        TC_CCR_CLKDIS;

    ADC->ADC_PTCR = ADC_PTCR_RXTDIS;

    uint32_t received =
        TOTAL_SAMPLES - ADC->ADC_RCR;

    // ====================================
    // USB DATA TRANSMISSION
    // ====================================

    if (!timeout && received == TOTAL_SAMPLES)
    {
        // Python 측에서 Native USB 포트를
        // 열었는지 확인
        if (SerialUSB.dtr() || SerialUSB.rts())
        {
            FrameHeader header = {
                {'T', 'D', 'O', 'A'},
                frame_id++,
                SAMPLE_COUNT,
                CHANNEL_COUNT,
                0x01,
                sizeof(dma_buffer)
            };

            uint32_t tx_start = DWT_CYCCNT;

            bool ok = send_usb(
                (const uint8_t*)&header,
                sizeof(header)
            );

            if (ok)
            {
                ok = send_usb(
                    (const uint8_t*)dma_buffer,
                    sizeof(dma_buffer)
                );
            }

            if (ok)
                SerialUSB.flush();

            uint32_t tx_us =
                (DWT_CYCCNT - tx_start) / MicroCycle;

            Serial.print("Frame: ");
            Serial.print(header.frame_id);

            Serial.print(" / Capture: ");
            Serial.print(capture_cycles / MicroCycle);

            Serial.print(" us / TX: ");
            Serial.print(tx_us);

            Serial.print(" us / ");
            Serial.println(ok ? "OK" : "FAIL");
        }
        else
        {
            Serial.println("USB Not Connected");
        }
    }
    else
    {
        Serial.print("PDC FAIL / Received: ");
        Serial.println(received);
    }

    // ====================================
    // FRAME PERIOD CONTROL (5Hz)
    // ====================================

    uint32_t loop_us =
        (DWT_CYCCNT - loop_start) / MicroCycle;

    if (loop_us < FRAME_PERIOD_US)
    {
        delay((FRAME_PERIOD_US - loop_us) / 1000);
    }
    else
    {
        Serial.print("FRAME OVERRUN: ");
        Serial.print(loop_us);
        Serial.println(" us");
    }
}